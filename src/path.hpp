#ifndef KATAL_SRC_PATH_HPP_
#define KATAL_SRC_PATH_HPP_

// Lowers an einsum over three or more operands to a chain of two-operand
// contractions along a given order, and lays out the intermediates they pass
// between them. Host-only bookkeeping: nothing here plans a kernel or touches a
// device, so the result can be checked without a GPU. slice_path picks labels
// to loop over so that the intermediates fit a memory limit; the plan in
// plan.cpp runs the steps once per slice.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <katal/equation.hpp>
#include <katal/error.hpp>
#include <katal/tensor_ref.hpp>
#include <katal/util/index.hpp>

namespace katal::detail {

using katal::PathPair;

/// One binary contraction of a lowered path.
struct PathStep {
  /// Operand ids: `0 .. n-1` are the einsum's inputs, `n + k` is the
  /// intermediate step `k` produces.
  std::size_t a = 0, b = 0;
  /// Labels of what the step produces. The last step produces the einsum's
  /// result, in its written order.
  util::Index labels;
  /// The step as a two-operand equation, e.g. `"klcd,ijcd->klij"`.
  std::string equation;
  /// Multiply-adds: the product of the extents of every label in either
  /// input. The FLOP count of a contraction is about twice this.
  double multiply_adds = 0;
  /// Bytes of the intermediate, dense. 0 for the last step, which writes the
  /// caller's output rather than workspace.
  std::uint64_t bytes = 0;
  /// Where the intermediate starts in the workspace, a multiple of
  /// `path_alignment`. 0 and meaningless for the last step.
  std::uint64_t offset = 0;
};

/// A lowered path: the steps in execution order and the workspace their
/// intermediates need.
struct Path {
  std::vector<PathStep> steps;
  /// Bytes from the start of the workspace to the end of the furthest
  /// intermediate. Intermediates whose lifetimes do not overlap share bytes,
  /// so this is the peak a memory limit is compared against. Kernel scratch
  /// is not included; it depends on the backend's kernel choice.
  std::uint64_t workspace = 0;
  /// Sum of every step's multiply-adds.
  double multiply_adds = 0;
};

/// Each intermediate starts on this boundary, which is what cuTENSOR asks of
/// its operands for the fastest kernels.
inline constexpr std::uint64_t path_alignment = 256;

inline std::uint64_t path_align_up(std::uint64_t n, std::uint64_t to,
                                   std::string_view text) {
  if (n > std::numeric_limits<std::uint64_t>::max() - (to - 1))
    throw Error(Errc::ExtentMismatch, text,
                "an intermediate is too large to address");
  return (n + to - 1) / to * to;
}

/// Bytes of a dense tensor with these labels. Throws on overflow.
inline std::uint64_t path_bytes(const util::Index& labels,
                                const std::array<std::int64_t, 256>& extent,
                                std::size_t element, std::string_view text) {
  std::uint64_t n = element;
  for (const util::Label l : labels) {
    const auto e =
        static_cast<std::uint64_t>(extent[static_cast<unsigned char>(l)]);
    if (n > std::numeric_limits<std::uint64_t>::max() / e)
      throw Error(Errc::ExtentMismatch, text,
                  "the intermediate \"" + std::string(labels) +
                      "\" is too large to address");
    n *= e;
  }
  return n;
}

/// One extent per label, indexed by the label's byte, agreed by every operand
/// that carries it; 0 for a label no operand has.
using LabelExtents = std::array<std::int64_t, 256>;

/// Checks `extents` against `equation`'s operands and gathers them per label.
/// Throws as lower_path does.
inline LabelExtents label_extents(
    const Equation& equation,
    std::span<const std::span<const std::int64_t>> extents) {
  const std::string_view text = equation.text();
  const std::size_t n = equation.n_operands();
  if (extents.size() != n)
    throw Error(Errc::RankMismatch, text,
                "the equation has " + std::to_string(n) + " operands but " +
                    std::to_string(extents.size()) + " extents were given");
  LabelExtents extent{};
  for (std::size_t i = 0; i < n; ++i) {
    const util::Index& labels = equation.operand(i);
    if (extents[i].size() != labels.rank())
      throw Error(Errc::RankMismatch, text,
                  "operand " + std::to_string(i) + " \"" + std::string(labels) +
                      "\" has " + std::to_string(labels.rank()) +
                      " labels but " + std::to_string(extents[i].size()) +
                      " extents");
    for (std::size_t m = 0; m < labels.rank(); ++m) {
      const std::int64_t e = extents[i][m];
      if (e <= 0)
        throw Error(Errc::ExtentMismatch, text,
                    "tensor extents must be positive");
      std::int64_t& known = extent[static_cast<unsigned char>(labels[m])];
      if (known != 0 && known != e)
        throw Error(Errc::ExtentMismatch, text,
                    std::string("label '") + labels[m] + "' has extents " +
                        std::to_string(known) + " and " + std::to_string(e));
      known = e;
    }
  }
  return extent;
}

/// lower_path over extents already gathered per label, which is how slicing
/// re-lowers a path at smaller extents.
inline Path lower_path_at(const Equation& equation, const LabelExtents& extent,
                          std::span<const PathPair> path, Dtype type) {
  const std::string_view text = equation.text();
  const std::size_t n = equation.n_operands();

  if (n < 2)
    throw Error(Errc::UnsupportedPattern, text,
                "a contraction path needs at least two operands");
  if (path.size() != n - 1)
    throw Error(Errc::UnsupportedPattern, text,
                "a path over " + std::to_string(n) + " operands has " +
                    std::to_string(n - 1) + " steps, not " +
                    std::to_string(path.size()));

  // The operands still waiting, as ids, and each id's labels.
  std::vector<std::size_t> pending(n);
  std::vector<util::Index> labels_of;
  for (std::size_t i = 0; i < n; ++i) {
    pending[i] = i;
    labels_of.push_back(equation.operand(i));
  }

  const std::size_t element = util::size_of(type);
  Path out;
  out.steps.reserve(n - 1);
  for (std::size_t k = 0; k < path.size(); ++k) {
    const auto [p, q] = path[k];
    if (p == q || p >= pending.size() || q >= pending.size())
      throw Error(Errc::UnsupportedPattern, text,
                  "path step " + std::to_string(k) + " is (" +
                      std::to_string(p) + ", " + std::to_string(q) +
                      "), which is not two distinct positions among " +
                      std::to_string(pending.size()) + " operands");

    PathStep step;
    step.a = pending[p];
    step.b = pending[q];
    pending.erase(pending.begin() +
                  static_cast<std::ptrdiff_t>(std::max(p, q)));
    pending.erase(pending.begin() +
                  static_cast<std::ptrdiff_t>(std::min(p, q)));

    const util::Index& a = labels_of[step.a];
    const util::Index& b = labels_of[step.b];
    const bool last = k + 1 == path.size();
    // Label sets are tables over every byte, not Index: the labels still
    // pending, or both inputs of a step together, can outnumber max_rank even
    // when no tensor does.
    std::array<bool, 256> in_step{};
    for (const util::Label l : a) in_step[static_cast<unsigned char>(l)] = true;
    for (const util::Label l : b) in_step[static_cast<unsigned char>(l)] = true;
    if (last) {
      step.labels = equation.result();
    } else {
      std::array<bool, 256> needed{};
      for (const util::Label l : equation.result())
        needed[static_cast<unsigned char>(l)] = true;
      for (const std::size_t id : pending)
        for (const util::Label l : labels_of[id])
          needed[static_cast<unsigned char>(l)] = true;
      for (const util::Index* input : {&a, &b})
        for (const util::Label l : *input)
          if (needed[static_cast<unsigned char>(l)] && !step.labels.contains(l))
            step.labels.push_back(l);
    }
    step.equation =
        std::string(a) + "," + std::string(b) + "->" + std::string(step.labels);

    // Each step must be a contraction Katal lowers on its own; say which
    // step failed as well as the einsum it came from.
    try {
      (void)Equation::parse(step.equation).classify();
    } catch (const Error& e) {
      throw Error(e.code(), text,
                  "path step " + std::to_string(k) + " \"" + step.equation +
                      "\": " + e.what());
    }

    step.multiply_adds = 1;
    for (std::size_t c = 0; c < in_step.size(); ++c)
      if (in_step[c]) step.multiply_adds *= static_cast<double>(extent[c]);
    out.multiply_adds += step.multiply_adds;
    if (!last) step.bytes = path_bytes(step.labels, extent, element, text);

    labels_of.push_back(step.labels);
    pending.push_back(n + k);
    out.steps.push_back(std::move(step));
  }

  // Lifetimes: intermediate n + k is written by step k and read by the step
  // that consumes it, and is live over both, since a step's output must not
  // overlap its inputs.
  std::vector<std::size_t> read_by(out.steps.size(), 0);
  for (std::size_t s = 0; s < out.steps.size(); ++s)
    for (const std::size_t id : {out.steps[s].a, out.steps[s].b})
      if (id >= n) read_by[id - n] = s;

  for (std::size_t k = 0; k + 1 < out.steps.size(); ++k) {
    // Byte ranges taken by intermediates alive at the same time as this one.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> taken;
    for (std::size_t j = 0; j < k; ++j)
      if (read_by[j] >= k)
        taken.emplace_back(out.steps[j].offset,
                           out.steps[j].offset + out.steps[j].bytes);
    std::sort(taken.begin(), taken.end());

    PathStep& step = out.steps[k];
    std::uint64_t offset = 0;
    for (const auto& [begin, end] : taken) {
      if (offset + step.bytes <= begin) break;
      offset = std::max(offset, path_align_up(end, path_alignment, text));
    }
    if (offset > std::numeric_limits<std::uint64_t>::max() - step.bytes)
      throw Error(Errc::ExtentMismatch, text,
                  "the intermediates are too large to address");
    step.offset = offset;
    out.workspace = std::max(out.workspace, offset + step.bytes);
  }
  return out;
}

/// Lowers `equation` along `path` into binary steps over intermediates whose
/// elements are `type`.
///
/// An intermediate keeps every label of its two inputs that a later operand
/// or the result still needs, in the order they first appear in its inputs;
/// every other label is summed in the step that produces it. Intermediates
/// are placed first-fit by lifetime: one is live from the step that writes it
/// through the step that reads it, and two whose lifetimes overlap never share
/// bytes.
///
/// `extents` holds one entry per operand, in the order the equation writes
/// them. Throws `Errc::RankMismatch` or `Errc::ExtentMismatch` for extents
/// that do not fit the equation, `Errc::UnsupportedPattern` for fewer than two
/// operands or a path that is not `n - 1` pairs of distinct, in-range
/// positions, and whatever classifying a step throws, naming that step.
inline Path lower_path(const Equation& equation,
                       std::span<const std::span<const std::int64_t>> extents,
                       std::span<const PathPair> path, Dtype type) {
  if (equation.n_operands() < 2)
    throw Error(Errc::UnsupportedPattern, equation.text(),
                "a contraction path needs at least two operands");
  return lower_path_at(equation, label_extents(equation, extents), path, type);
}

/// One label a sliced path loops over. Each pass covers `chunk` consecutive
/// values of it, except the last, which covers what is left.
struct Slice {
  util::Label label = 0;
  /// The label's full extent.
  std::int64_t extent = 0;
  /// Values per pass, at most `extent`.
  std::int64_t chunk = 0;
  /// Passes along this label: `extent / chunk`, rounded up.
  std::int64_t count = 0;
  /// Values in the last pass: `chunk` unless the extent does not divide.
  std::int64_t remainder() const noexcept {
    return extent - (count - 1) * chunk;
  }
};

/// A path with some labels sliced so that its intermediates fit a limit.
struct SlicedPath {
  /// The sliced labels; empty when the path fits as it is.
  std::vector<Slice> slices;
  /// The path lowered at each sliced label's chunk, so its workspace is the
  /// peak of any pass.
  Path path;
  /// Times the chain of steps runs: the product of every slice's count.
  std::uint64_t passes = 1;
  /// Multiply-adds over every pass. A step that lacks a sliced label repeats
  /// its whole work on each pass along it, which is what slicing costs.
  double multiply_adds = 0;
};

/// The most labels slice_path slices at once. Each step plans one kernel per
/// combination of full and short chunks among its sliced labels, so this
/// bounds a step at 16 kernels.
inline constexpr std::size_t max_sliced_labels = 4;

/// Multiply-adds of `path`, lowered at full extents, when the labels in
/// `count` with a count above one are each split into that many passes.
inline double sliced_multiply_adds(const Equation& equation, const Path& path,
                                   const LabelExtents& count) {
  const std::size_t n = equation.n_operands();
  const auto labels_of = [&](std::size_t id) -> const util::Index& {
    return id < n ? equation.operand(id) : path.steps[id - n].labels;
  };
  double total = 0;
  for (const PathStep& step : path.steps) {
    std::array<bool, 256> in_step{};
    for (const std::size_t id : {step.a, step.b})
      for (const util::Label l : labels_of(id))
        in_step[static_cast<unsigned char>(l)] = true;
    double repeats = 1;
    for (std::size_t c = 0; c < count.size(); ++c)
      if (count[c] > 1 && !in_step[c]) repeats *= static_cast<double>(count[c]);
    total += step.multiply_adds * repeats;
  }
  return total;
}

/// Chooses labels to slice so that the intermediates of `equation` along
/// `path` need at most `limit` bytes, recomputing as little as it can.
///
/// Greedy: starting unsliced, each round doubles the passes along one label
/// (a label an intermediate carries, and at most `max_sliced_labels` of them),
/// taking the change that lowers the peak for the fewest total multiply-adds.
/// When no single change lowers the peak, as when two intermediates that never
/// coexist both reach it, it takes the cheapest change that shrinks the
/// intermediates' total instead. Slicing a label the result keeps costs
/// nothing for the steps that carry it; slicing a summed label also costs
/// nothing there, but each pass then adds into the result.
///
/// Throws `Errc::WorkspaceTooSmall` if no slicing fits, and whatever
/// lower_path throws.
inline SlicedPath slice_path(
    const Equation& equation,
    std::span<const std::span<const std::int64_t>> extents,
    std::span<const PathPair> path, Dtype type, std::uint64_t limit) {
  const LabelExtents full = label_extents(equation, extents);
  const Path unsliced = lower_path_at(equation, full, path, type);

  SlicedPath out;
  out.path = unsliced;
  out.multiply_adds = unsliced.multiply_adds;
  if (unsliced.workspace <= limit) return out;

  // Labels worth slicing: only an intermediate's labels change its size.
  std::array<bool, 256> candidate{};
  for (std::size_t k = 0; k + 1 < unsliced.steps.size(); ++k)
    for (const util::Label l : unsliced.steps[k].labels)
      candidate[static_cast<unsigned char>(l)] = true;

  const auto total_bytes = [](const Path& p) {
    double bytes = 0;
    for (const PathStep& step : p.steps)
      bytes += static_cast<double>(step.bytes);
    return bytes;
  };

  LabelExtents chunk = full;
  LabelExtents count{};
  for (std::size_t c = 0; c < count.size(); ++c) count[c] = 1;
  std::size_t sliced = 0;
  Path current = unsliced;

  while (current.workspace > limit) {
    struct Move {
      std::size_t label = 0;
      std::int64_t chunk = 0, count = 0;
      Path path;
      double cost = 0;
    };
    std::optional<Move> peak_move, shrink_move;
    for (std::size_t c = 0; c < candidate.size(); ++c) {
      if (!candidate[c] || chunk[c] == 1) continue;
      if (count[c] == 1 && sliced == max_sliced_labels) continue;
      const std::int64_t e = full[c];
      const std::int64_t passes = std::min(e, 2 * count[c]);
      const std::int64_t size = (e + passes - 1) / passes;
      LabelExtents trial_chunk = chunk;
      LabelExtents trial_count = count;
      trial_chunk[c] = size;
      trial_count[c] = (e + size - 1) / size;
      Move move{c, size, trial_count[c],
                lower_path_at(equation, trial_chunk, path, type), 0};
      move.cost = sliced_multiply_adds(equation, unsliced, trial_count);
      const auto better = [&](const std::optional<Move>& best) {
        return !best || move.cost < best->cost ||
               (move.cost == best->cost &&
                move.path.workspace < best->path.workspace);
      };
      if (move.path.workspace < current.workspace) {
        if (better(peak_move)) peak_move = std::move(move);
      } else if (total_bytes(move.path) < total_bytes(current)) {
        if (better(shrink_move)) shrink_move = std::move(move);
      }
    }
    std::optional<Move>& taken = peak_move ? peak_move : shrink_move;
    if (!taken)
      throw Error(Errc::WorkspaceTooSmall, equation.text(),
                  "the intermediates need " +
                      std::to_string(current.workspace) +
                      " bytes even sliced along " + std::to_string(sliced) +
                      " label(s), but the limit is " + std::to_string(limit));
    if (count[taken->label] == 1) ++sliced;
    chunk[taken->label] = taken->chunk;
    count[taken->label] = taken->count;
    current = std::move(taken->path);
  }

  out.path = std::move(current);
  out.multiply_adds = sliced_multiply_adds(equation, unsliced, count);
  for (std::size_t c = 0; c < count.size(); ++c) {
    if (count[c] == 1) continue;
    out.slices.push_back(
        {static_cast<util::Label>(c), full[c], chunk[c], count[c]});
    const auto passes = static_cast<std::uint64_t>(count[c]);
    if (out.passes > std::numeric_limits<std::uint64_t>::max() / passes)
      throw Error(Errc::WorkspaceTooSmall, equation.text(),
                  "fitting the intermediates would take too many passes");
    out.passes *= passes;
  }
  return out;
}

}  // namespace katal::detail

#endif  // KATAL_SRC_PATH_HPP_

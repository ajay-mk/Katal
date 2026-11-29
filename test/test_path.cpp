#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

#include "enum_names.hpp"
#include "path.hpp"
#include "thrown.hpp"
#include <catch2/catch_test_macros.hpp>

#include <katal/equation.hpp>

using katal::Dtype;
using katal::Equation;
using katal::Errc;
using katal::detail::lower_path;
using katal::detail::Path;
using katal::detail::PathPair;
using katal::test::thrown_code;

namespace {

// Holds the extents so the spans lower_path takes stay valid.
struct Shapes {
  std::vector<std::vector<std::int64_t>> extents;
  std::vector<std::span<const std::int64_t>> spans;

  Shapes(std::initializer_list<std::vector<std::int64_t>> list)
      : extents(list) {
    for (const auto& e : extents) spans.emplace_back(e);
  }
};

Path lower(std::string_view text, const Shapes& shapes,
           std::vector<PathPair> path, Dtype type = Dtype::F64) {
  return lower_path(Equation::parse(text), shapes.spans, path, type);
}

std::vector<std::string> equations(const Path& p) {
  std::vector<std::string> out;
  for (const auto& s : p.steps) out.push_back(s.equation);
  return out;
}

}  // namespace

TEST_CASE("two operands lower to one step and need no workspace", "[path]") {
  const Path p = lower("ik,kj->ij", {{2, 3}, {3, 5}}, {{0, 1}});
  REQUIRE(equations(p) == std::vector<std::string>{"ik,kj->ij"});
  CHECK(p.steps[0].a == 0);
  CHECK(p.steps[0].b == 1);
  CHECK(p.steps[0].bytes == 0);
  CHECK(p.steps[0].multiply_adds == 2.0 * 3 * 5);
  CHECK(p.workspace == 0);
}

TEST_CASE("the path decides which intermediate is built", "[path]") {
  // A ladder-like term through an intermediate: the order picks between an
  // o^4 intermediate and a v^4 one.
  const std::int64_t o = 4, v = 10;
  const Shapes shapes{{o, o, v, v}, {o, o, v, v}, {o, o, v, v}};
  const std::string text = "klcd,ijcd,klab->ijab";

  SECTION("hole-hole intermediate first") {
    const Path p = lower(text, shapes, {{0, 1}, {0, 1}});
    REQUIRE(equations(p) ==
            std::vector<std::string>{"klcd,ijcd->klij", "klab,klij->ijab"});
    CHECK(p.steps[0].a == 0);
    CHECK(p.steps[0].b == 1);
    CHECK(p.steps[1].a == 2);
    CHECK(p.steps[1].b == 3);  // the intermediate
    CHECK(p.steps[0].bytes == static_cast<std::uint64_t>(o * o * o * o * 8));
    CHECK(p.workspace == p.steps[0].bytes);
    const double cost = static_cast<double>(o * o * o * o * v * v);
    CHECK(p.multiply_adds == 2 * cost);
  }

  SECTION("particle-particle intermediate first") {
    const Path p = lower(text, shapes, {{0, 2}, {0, 1}});
    REQUIRE(equations(p) ==
            std::vector<std::string>{"klcd,klab->cdab", "ijcd,cdab->ijab"});
    CHECK(p.steps[0].bytes == static_cast<std::uint64_t>(v * v * v * v * 8));
    CHECK(p.workspace == p.steps[0].bytes);
    const double cost = static_cast<double>(o * o * v * v * v * v);
    CHECK(p.multiply_adds == 2 * cost);
  }

  SECTION("element size follows the given type") {
    const Path p = lower(text, shapes, {{0, 1}, {0, 1}}, Dtype::C64);
    CHECK(p.steps[0].bytes == static_cast<std::uint64_t>(o * o * o * o * 16));
  }
}

TEST_CASE("intermediates keep only the labels still needed", "[path]") {
  SECTION("a triples-like term") {
    const Path p =
        lower("ijae,ekbc,kl->ijlabc", {{2, 3, 5, 7}, {7, 4, 5, 5}, {4, 3}},
              {{0, 1}, {0, 1}});
    REQUIRE(equations(p) ==
            std::vector<std::string>{"ijae,ekbc->ijakbc", "kl,ijakbc->ijlabc"});
    CHECK(p.steps[0].bytes == 2u * 3 * 5 * 4 * 5 * 5 * 8);
  }

  SECTION("a diagonal input is read along its diagonal") {
    const Path p =
        lower("iij,jk,kl->il", {{3, 3, 4}, {4, 5}, {5, 6}}, {{0, 1}, {0, 1}});
    REQUIRE(equations(p) ==
            std::vector<std::string>{"iij,jk->ik", "kl,ik->il"});
    CHECK(p.steps[0].multiply_adds == 3.0 * 4 * 5);
  }

  SECTION("a pair with no shared label is an outer product") {
    const Path p =
        lower("ij,kl,jl->ik", {{2, 3}, {4, 5}, {3, 5}}, {{0, 1}, {0, 1}});
    REQUIRE(equations(p) ==
            std::vector<std::string>{"ij,kl->ijkl", "jl,ijkl->ik"});
    CHECK(p.steps[0].multiply_adds == 2.0 * 3 * 4 * 5);
  }

  SECTION("a label only one input carries is summed in its first step") {
    const Path p =
        lower("abx,bc,cd->ad", {{2, 3, 7}, {3, 4}, {4, 5}}, {{0, 1}, {0, 1}});
    REQUIRE(equations(p) ==
            std::vector<std::string>{"abx,bc->ac", "cd,ac->ad"});
  }
}

TEST_CASE("intermediates whose lifetimes do not overlap share bytes",
          "[path]") {
  // ab,bc -> I5 (steps 0..1), cd,I5 -> I6 (1..2), de,I6 -> I7 (2..3), then
  // ef,I7 -> af. I5 is dead once I7 is written, so I7 reuses its bytes.
  const Shapes shapes{{4, 4}, {4, 4}, {4, 4}, {4, 4}, {4, 4}};
  const Path p =
      lower("ab,bc,cd,de,ef->af", shapes, {{0, 1}, {0, 3}, {0, 2}, {0, 1}});
  REQUIRE(equations(p) == std::vector<std::string>{"ab,bc->ac", "cd,ac->da",
                                                   "de,da->ea", "ef,ea->af"});
  const std::uint64_t bytes = 4 * 4 * 8;
  CHECK(p.steps[0].offset == 0);
  CHECK(p.steps[1].offset == katal::detail::path_alignment);
  CHECK(p.steps[2].offset == 0);
  CHECK(p.workspace == katal::detail::path_alignment + bytes);
  for (const auto& s : p.steps)
    CHECK(s.offset % katal::detail::path_alignment == 0);
}

TEST_CASE("two intermediates read by the same step are both kept", "[path]") {
  // (ab,bc) and (cd,de) are both live when the last step reads them.
  const Shapes shapes{{4, 4}, {4, 4}, {4, 4}, {4, 4}};
  const Path p = lower("ab,bc,cd,de->ae", shapes, {{0, 1}, {0, 1}, {0, 1}});
  REQUIRE(equations(p) ==
          std::vector<std::string>{"ab,bc->ac", "cd,de->ce", "ac,ce->ae"});
  CHECK(p.steps[0].offset == 0);
  CHECK(p.steps[1].offset == katal::detail::path_alignment);
  CHECK(p.workspace == katal::detail::path_alignment + 4 * 4 * 8);
}

TEST_CASE("label sets may outnumber the rank limit", "[path]") {
  if (katal::max_rank > 12) SKIP("needs more labels than max_rank");

  SECTION("labels still pending across many operands") {
    // Thirteen rank-2 operands: no tensor exceeds rank 2, but the labels
    // later operands still need do.
    std::string text;
    std::vector<std::vector<std::int64_t>> extents;
    for (char c = 'a'; c < 'n'; ++c) {
      if (!text.empty()) text += ',';
      text += std::string{c, static_cast<char>(c + 1)};
      extents.push_back({2, 2});
    }
    text += "->an";
    std::vector<std::span<const std::int64_t>> spans(extents.begin(),
                                                     extents.end());
    std::vector<PathPair> path(12, PathPair{0, 1});
    const Path p = lower_path(Equation::parse(text), spans, path, Dtype::F64);
    CHECK(p.steps.size() == 12);
    CHECK(p.steps.back().equation.ends_with("->an"));
  }

  SECTION("a step whose two inputs share no label") {
    const Shapes shapes{{2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2}, {2, 2}};
    const Path p = lower("abcdefg,hijklmn,ah->", shapes, {{0, 1}, {0, 1}});
    REQUIRE(equations(p) ==
            std::vector<std::string>{"abcdefg,hijklmn->ah", "ah,ah->"});
    CHECK(p.steps[0].multiply_adds == 16384.0);
  }
}

TEST_CASE("bad paths and shapes are refused", "[path]") {
  const Shapes three{{2, 3}, {3, 4}, {4, 5}};
  const auto code = [](auto&& f) { return thrown_code(f); };

  CHECK(code([&] { lower("ab,bc,cd->ad", three, {{0, 1}}); }) ==
        Errc::UnsupportedPattern);
  CHECK(code([&] { lower("ab,bc,cd->ad", three, {{0, 1}, {0, 1}, {0, 1}}); }) ==
        Errc::UnsupportedPattern);
  CHECK(code([&] { lower("ab,bc,cd->ad", three, {{0, 0}, {0, 1}}); }) ==
        Errc::UnsupportedPattern);
  CHECK(code([&] { lower("ab,bc,cd->ad", three, {{0, 3}, {0, 1}}); }) ==
        Errc::UnsupportedPattern);
  // After the first step only two operands remain.
  CHECK(code([&] { lower("ab,bc,cd->ad", three, {{0, 1}, {0, 2}}); }) ==
        Errc::UnsupportedPattern);
  CHECK(code([&] { lower("ab->ba", {{2, 3}}, {}); }) ==
        Errc::UnsupportedPattern);

  CHECK(code([&] {
          lower("ab,bc,cd->ad", {{2, 3}, {3, 4}}, {{0, 1}, {0, 1}});
        }) == Errc::RankMismatch);
  CHECK(code([&] {
          lower("ab,bc,cd->ad", {{2, 3}, {3}, {4, 5}}, {{0, 1}, {0, 1}});
        }) == Errc::RankMismatch);
  CHECK(code([&] {
          lower("ab,bc,cd->ad", {{2, 3}, {9, 4}, {4, 5}}, {{0, 1}, {0, 1}});
        }) == Errc::ExtentMismatch);
  CHECK(code([&] {
          lower("ab,bc,cd->ad", {{2, 0}, {0, 4}, {4, 5}}, {{0, 1}, {0, 1}});
        }) == Errc::ExtentMismatch);
}

TEST_CASE("a step Katal cannot lower is named in the error", "[path]") {
  // The result repeats a label, which the last step cannot write.
  try {
    lower("ab,bc,cd->aa", {{2, 3}, {3, 4}, {4, 2}}, {{0, 1}, {0, 1}});
    FAIL("expected a throw");
  } catch (const katal::Error& e) {
    CHECK(e.code() == Errc::UnsupportedPattern);
    CHECK(std::string(e.what()).find("path step 1") != std::string::npos);
  }
}

TEST_CASE("an intermediate too large to address is refused", "[path]") {
  const std::int64_t huge = std::int64_t{1} << 40;
  CHECK(thrown_code([&] {
          lower("ab,cd,bd->ac", {{huge, 2}, {huge, 2}, {2, 2}},
                {{0, 1}, {0, 1}});
        }) == Errc::ExtentMismatch);
}

TEST_CASE("a path that fits its limit is not sliced", "[path][slice]") {
  const Shapes shapes{{3, 3, 5, 5}, {3, 3, 5, 5}, {3, 5}, {3, 5}};
  const std::vector<PathPair> path{{0, 1}, {1, 2}, {0, 1}};
  const auto sliced =
      katal::detail::slice_path(Equation::parse("ijcd,klcd,ka,lb->ijab"),
                                shapes.spans, path, Dtype::F64, 1 << 20);
  CHECK(sliced.slices.empty());
  CHECK(sliced.passes == 1);
  CHECK(sliced.multiply_adds == sliced.path.multiply_adds);
}

TEST_CASE("slicing a label every step carries repeats no work",
          "[path][slice]") {
  // Along (0, 1) first, "ij,jk->ik" keeps 8 x 8 doubles, 512 bytes, for
  // "ik,kl->il". Both steps carry i and k, so slicing either fits 256 bytes
  // without repeating any multiply-add.
  const Shapes shapes{{8, 2}, {2, 8}, {8, 3}};
  const std::vector<PathPair> path{{0, 1}, {0, 1}};
  const auto sliced = katal::detail::slice_path(
      Equation::parse("ij,jk,kl->il"), shapes.spans, path, Dtype::F64, 256);
  REQUIRE(!sliced.slices.empty());
  CHECK(sliced.path.workspace <= 256);
  CHECK(sliced.multiply_adds == 8.0 * 2 * 8 + 8.0 * 8 * 3);
  std::uint64_t passes = 1;
  for (const auto& s : sliced.slices) {
    CHECK(s.chunk * (s.count - 1) < s.extent);
    CHECK(s.remainder() > 0);
    passes *= static_cast<std::uint64_t>(s.count);
  }
  CHECK(sliced.passes == passes);
}

TEST_CASE("slicing picks a label that shrinks the intermediate",
          "[path][slice]") {
  // Along (1, 2) first, "jb,bc->jc" keeps 64 x 1 doubles for "aj,jc->ac".
  // c has extent 1, so only slicing j, which the last step sums, can bring
  // it under 256 bytes.
  const Shapes shapes{{2, 64}, {64, 3}, {3, 1}};
  const std::vector<PathPair> path{{1, 2}, {0, 1}};
  const auto sliced = katal::detail::slice_path(
      Equation::parse("aj,jb,bc->ac"), shapes.spans, path, Dtype::F64, 256);
  REQUIRE(sliced.slices.size() == 1);
  CHECK(sliced.slices[0].label == 'j');
  CHECK(sliced.slices[0].chunk * 8 <= 256);
}

TEST_CASE("slicing that cannot reach the limit throws", "[path][slice]") {
  const Shapes shapes{{4, 4}, {4, 4}, {4, 4}};
  const std::vector<PathPair> path{{0, 1}, {0, 1}};
  // Even one element of the intermediate is 8 bytes.
  CHECK(thrown_code([&] {
          (void)katal::detail::slice_path(Equation::parse("ij,jk,kl->il"),
                                          shapes.spans, path, Dtype::F64, 4);
        }) == Errc::WorkspaceTooSmall);
}

TEST_CASE("slicing a label a step lacks repeats that step", "[path][slice]") {
  // Along (1, 2) first: "bc,cd->bd", then "ab,bd->ad". Two passes along a
  // run the first step, which lacks a, twice; the second step, which has a,
  // does half its work in each.
  const Shapes shapes{{2, 3}, {3, 4}, {4, 5}};
  const std::vector<PathPair> path{{1, 2}, {0, 1}};
  const Equation eq = Equation::parse("ab,bc,cd->ad");
  const Path unsliced = lower_path(eq, shapes.spans, path, Dtype::F64);
  katal::detail::LabelExtents count{};
  for (auto& c : count) c = 1;
  count[static_cast<unsigned char>('a')] = 2;
  CHECK(katal::detail::sliced_multiply_adds(eq, unsliced, count) ==
        2 * (3.0 * 4 * 5) + 2.0 * 3 * 5);
}

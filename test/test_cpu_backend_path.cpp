// Contractions along a path through the whole frontend, with the CPU
// reference backend in place of cuTENSOR, so no device is needed: unsliced,
// and sliced to fit a memory limit. Each result is checked against the
// brute-force reference_einsum.

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "cpu_backend.hpp"
#include "enum_names.hpp"
#include "numeric.hpp"
#include "reference.hpp"
#include "thrown.hpp"
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <katal/context.hpp>
#include <katal/equation.hpp>
#include <katal/plan.hpp>
#include <katal/tensor_ref.hpp>

namespace {

using namespace katal;
using katal::test::close;
using katal::test::count;
using katal::test::cpu_context;
using katal::test::HostAllocator;
using katal::test::random_values;
using katal::test::reference_einsum;
using katal::test::thrown_code;

using Shape = std::vector<std::int64_t>;
using Path = std::vector<PathPair>;

template <class T>
TensorRef ref(std::vector<T>& v, const Shape& shape,
              Layout layout = Layout::ColumnMajor) {
  return make_ref(static_cast<void*>(v.data()), dtype_of<T>, shape, layout);
}

/// Random inputs and output for an equation, and the reference result.
template <class T>
struct Problem {
  std::vector<Shape> shapes;
  Shape result;
  std::vector<std::vector<T>> data;
  std::vector<T> got, want;
  std::vector<TensorRef> refs;
  std::vector<ConstTensorRef> inputs;

  Problem(const char* equation, std::vector<Shape> in, Shape out, T alpha,
          T beta, Layout layout = Layout::ColumnMajor)
      : shapes(std::move(in)), result(std::move(out)) {
    std::uint32_t seed = 1;
    for (const Shape& s : shapes)
      data.push_back(random_values<T>(count(s), seed++));
    for (std::size_t k = 0; k < shapes.size(); ++k)
      refs.push_back(ref(data[k], shapes[k], layout));
    for (const TensorRef& r : refs) inputs.push_back(r);
    got = random_values<T>(count(result), 99);
    want = got;
    reference_einsum<T>(Equation::parse(equation), alpha, refs, beta,
                        ref(want, result, layout));
  }
};

/// The path einsum on the CPU backend against reference_einsum. Returns the
/// plan's passes, so a caller can tell whether it sliced.
template <class T>
std::uint64_t check_path(const char* equation, std::vector<Shape> in, Shape out,
                         const Path& path, Config config = {},
                         Layout layout = Layout::ColumnMajor) {
  CAPTURE(equation, layout, config.memory_limit);
  const Context context = cpu_context(config);
  const T alpha(1.5), beta(-0.5);
  Problem<T> p(equation, std::move(in), std::move(out), alpha, beta, layout);
  const TensorRef d = ref(p.got, p.result, layout);
  const std::shared_ptr<const Plan> plan =
      cached_plan(context, equation, p.inputs, d, path);
  if (config.memory_limit != 0)
    CHECK(plan->workspace_size() <= config.memory_limit);
  einsum(equation, alpha, p.inputs, beta, d, path, {}, {}, context,
         HostAllocator{});
  CHECK(close(p.got, p.want));
  return plan->passes();
}

// A CCSD-like ladder term: two amplitudes and two integrals.
constexpr const char* ladder = "ijcd,klcd,ka,lb->ijab";
const std::vector<Shape> ladder_shapes{
    {3, 3, 5, 5}, {3, 3, 5, 5}, {3, 5}, {3, 5}};
const Shape ladder_result{3, 3, 5, 5};
const Path ladder_path{{0, 1}, {1, 2}, {0, 1}};

}  // namespace

TEMPLATE_TEST_CASE("a path plan contracts as the reference does",
                   "[cpu_backend][path]", float, double, std::complex<float>,
                   std::complex<double>) {
  using T = TestType;
  SECTION("four operands along a given path") {
    CHECK(check_path<T>(ladder, ladder_shapes, ladder_result, ladder_path) ==
          1);
  }
  SECTION("an empty path contracts left to right") {
    check_path<T>(ladder, ladder_shapes, ladder_result, {});
  }
  SECTION("another order gives the same numbers") {
    check_path<T>(ladder, ladder_shapes, ladder_result,
                  {{2, 3}, {0, 2}, {0, 1}});
  }
  SECTION("in row-major layout") {
    check_path<T>(ladder, ladder_shapes, ladder_result, ladder_path, {},
                  Layout::RowMajor);
  }
  SECTION("three operands as two steps") {
    check_path<T>("ij,jk,kl->il", {{2, 3}, {3, 4}, {4, 5}}, {2, 5},
                  {{1, 2}, {0, 1}});
  }
  SECTION("two operands as one step") {
    check_path<T>("ij,jk->ik", {{2, 3}, {3, 4}}, {2, 4}, {});
  }
  SECTION("five operands, a label summed out of one input alone") {
    check_path<T>("ai,bj,ijcd,ck,dle->abkl",
                  {{2, 3}, {2, 3}, {3, 3, 4, 4}, {4, 2}, {4, 2, 3}},
                  {2, 2, 2, 2}, {{0, 2}, {0, 3}, {0, 2}, {0, 1}});
  }
}

TEMPLATE_TEST_CASE("a memory limit slices a path plan to fit",
                   "[cpu_backend][path][slice]", float, double,
                   std::complex<float>, std::complex<double>) {
  using T = TestType;
  // Unsliced, the ladder keeps "ijkl" (3^4 elements) and then "ijla" (3^3 x
  // 5) alive; a limit below that forces slicing.
  Config config;
  SECTION("a limit the path already fits leaves it whole") {
    config.memory_limit = 1 << 20;
    CHECK(check_path<T>(ladder, ladder_shapes, ladder_result, ladder_path,
                        config) == 1);
  }
  SECTION("a tight limit slices it, and the numbers still agree") {
    config.memory_limit = 1024;
    CHECK(check_path<T>(ladder, ladder_shapes, ladder_result, ladder_path,
                        config) > 1);
  }
  SECTION("the tightest limit, in row-major layout") {
    config.memory_limit = 512;
    CHECK(check_path<T>(ladder, ladder_shapes, ladder_result, ladder_path,
                        config, Layout::RowMajor) > 1);
  }
  SECTION("extents that do not divide leave a short last chunk") {
    config.memory_limit = 1024;
    CHECK(check_path<T>(ladder, {{5, 3, 7, 7}, {3, 3, 7, 7}, {3, 5}, {3, 5}},
                        {5, 3, 5, 5}, ladder_path, config) > 1);
  }
  SECTION("a summed label sliced adds its passes into the result") {
    // Along (1, 2) the only intermediate is "jc", 64 x 2 doubles, whose j
    // the last step sums. Slicing c alone cannot bring it under 256 bytes,
    // so j is sliced too, and its passes add into the result.
    config.memory_limit = 256;
    CHECK(check_path<T>("aj,jb,bc->ac", {{2, 64}, {64, 3}, {3, 2}}, {2, 2},
                        {{1, 2}, {0, 1}}, config) > 1);
  }
}

TEST_CASE("PlanOptions::workspace_limit slices a path plan too",
          "[cpu_backend][path][slice]") {
  const Context context = cpu_context();
  Problem<double> p(ladder, ladder_shapes, ladder_result, 1.0, 0.0);
  PlanOptions options;
  options.workspace_limit = 1024;
  const Plan plan = make_plan(context, Equation::parse(ladder), p.inputs,
                              ref(p.got, p.result), ladder_path, options);
  CHECK(plan.passes() > 1);
  CHECK(plan.workspace_size() <= 1024);

  // The context's limit wins when it is the smaller.
  Config config;
  config.memory_limit = 512;
  const Context capped = cpu_context(config);
  const Plan smaller = make_plan(capped, Equation::parse(ladder), p.inputs,
                                 ref(p.got, p.result), ladder_path, options);
  CHECK(smaller.workspace_size() <= 512);
  CHECK(smaller.passes() > plan.passes());
}

TEST_CASE("a sliced path plan writes d apart from c", "[cpu_backend][path]") {
  Config config;
  config.memory_limit = 1024;
  const Context context = cpu_context(config);
  const double alpha = 2.0, beta = 0.5;
  Problem<double> p(ladder, ladder_shapes, ladder_result, alpha, beta);
  const std::vector<double> c = p.got;
  std::vector<double> d(c.size(), -7.0);
  TensorRef out = ref(d, p.result);
  out.alignment = std::min(out.alignment, alignment_of(c.data()));
  const Plan plan =
      make_plan(context, Equation::parse(ladder), p.inputs, out, ladder_path);
  REQUIRE(plan.passes() > 1);
  std::vector<const void*> pointers;
  for (const ConstTensorRef& t : p.inputs) pointers.push_back(t.data);
  HostAllocator host;
  const Workspace w = host.allocate(plan.workspace_size(), {});
  plan.execute(alpha, pointers, beta, c.data(), d.data(), w);
  host.deallocate(w, {});
  CHECK(close(d, p.want));
  CHECK(c == p.got);
}

TEST_CASE("a path plan refuses what it cannot do", "[cpu_backend][path]") {
  const Context context = cpu_context();
  Problem<double> p(ladder, ladder_shapes, ladder_result, 1.0, 0.0);
  const Equation eq = Equation::parse(ladder);
  const TensorRef d = ref(p.got, p.result);

  SECTION("a limit no slicing fits") {
    Config config;
    config.memory_limit = 100;
    const Context tight = cpu_context(config);
    CHECK(thrown_code([&] {
            (void)make_plan(tight, eq, p.inputs, d, ladder_path);
          }) == Errc::WorkspaceTooSmall);
  }
  SECTION("too few tensors") {
    CHECK(thrown_code([&] {
            (void)make_plan(context, eq, std::span(p.inputs).first(3), d,
                            ladder_path);
          }) == Errc::RankMismatch);
  }
  SECTION("an output the labels do not shape") {
    const Shape wrong{3, 3, 5, 4};
    TensorRef bad = d;
    bad.extent = wrong;
    CHECK(thrown_code([&] {
            (void)make_plan(context, eq, p.inputs, bad, ladder_path);
          }) == Errc::ExtentMismatch);
  }
  SECTION("a path of the wrong length") {
    const Path short_path{{0, 1}};
    CHECK(thrown_code([&] {
            (void)make_plan(context, eq, p.inputs, d, short_path);
          }) == Errc::UnsupportedPattern);
  }
  SECTION("the wrong number of pointers, or the wrong execute") {
    const Plan plan = make_plan(context, eq, p.inputs, d, ladder_path);
    const std::array<const void*, 2> two{p.inputs[0].data, p.inputs[1].data};
    CHECK(thrown_code([&] {
            plan.execute(1.0, two, 0.0, d.data, d.data, {});
          }) == Errc::UnsupportedPattern);
    CHECK(thrown_code([&] {
            plan.execute(1.0, two[0], two[1], 0.0, d.data, d.data, {});
          }) == Errc::UnsupportedPattern);
  }
  SECTION("a workspace too small or misaligned") {
    const Plan plan = make_plan(context, eq, p.inputs, d, ladder_path);
    REQUIRE(plan.workspace_size() > 0);
    std::vector<const void*> pointers;
    for (const ConstTensorRef& t : p.inputs) pointers.push_back(t.data);
    HostAllocator host;
    const Workspace w = host.allocate(plan.workspace_size() + 256, {});
    CHECK(thrown_code([&] {
            plan.execute(1.0, pointers, 0.0, d.data, d.data,
                         {w.ptr, plan.workspace_size() - 1});
          }) == Errc::WorkspaceTooSmall);
    CHECK(thrown_code([&] {
            plan.execute(
                1.0, pointers, 0.0, d.data, d.data,
                {static_cast<std::byte*>(w.ptr) + 8, plan.workspace_size()});
          }) == Errc::UnsupportedPattern);
    host.deallocate(w, {});
  }
}

TEST_CASE("the cache keys a path plan on its path", "[cpu_backend][path]") {
  const Context context = cpu_context();
  Problem<double> p(ladder, ladder_shapes, ladder_result, 1.0, 0.0);
  const TensorRef d = ref(p.got, p.result);
  const Path other{{2, 3}, {0, 2}, {0, 1}};
  const auto first = cached_plan(context, ladder, p.inputs, d, ladder_path);
  CHECK(cached_plan(context, ladder, p.inputs, d, ladder_path) == first);
  CHECK(cached_plan(context, ladder, p.inputs, d, other) != first);
}

TEST_CASE("the memory limit caps every plan's workspace",
          "[cpu_backend][slice]") {
  // "ijk,jl->l" sums i and k out of the first input into the workspace
  // first: 3 doubles, rounded up to 256 bytes. A limit below that refuses
  // the plan instead of exceeding it.
  std::vector<double> a(2 * 3 * 4), b(3 * 5), d(5);
  const Shape sa{2, 3, 4}, sb{3, 5}, sd{5};
  const Equation eq = Equation::parse("ijk,jl->l");
  CHECK(make_plan(cpu_context(), eq, ref(a, sa), ref(b, sb), ref(d, sd))
            .workspace_size() > 0);
  Config config;
  config.memory_limit = 64;
  CHECK(thrown_code([&] {
          (void)make_plan(cpu_context(config), eq, ref(a, sa), ref(b, sb),
                          ref(d, sd));
        }) == Errc::WorkspaceTooSmall);
}

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cuda_memory.hpp"
#include "enum_names.hpp"
#include "reference.hpp"
#include "thrown.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime.h>

#include <katal/plan.hpp>

namespace {

using katal::test::thrown_code;

bool have_gpu() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

std::size_t elements(std::span<const std::int64_t> extent) {
  std::int64_t n = 1;
  for (const std::int64_t e : extent) n *= e;
  return static_cast<std::size_t>(n);
}

template <class T>
std::unique_ptr<T, katal::test::DeviceFree> to_device(
    const std::vector<T>& host) {
  T* data = nullptr;
  REQUIRE(cudaMalloc(&data, host.size() * sizeof(T)) == cudaSuccess);
  std::unique_ptr<T, katal::test::DeviceFree> owned(data);
  REQUIRE(cudaMemcpy(data, host.data(), host.size() * sizeof(T),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  return owned;
}

struct StreamDestroy {
  void operator()(cudaStream_t stream) const noexcept {
    cudaStreamDestroy(stream);
  }
};

constexpr std::array<std::int64_t, 4> ea{8, 8, 16, 16}, eb{8, 8, 16, 16},
    ed{8, 8, 8, 8};
const char* const equation = "ijab,cdba->ijdc";

}  // namespace

TEST_CASE("an autotuned contraction is right on every execution", "[gpu]") {
  if (!have_gpu()) SKIP("no CUDA device");
  std::vector<double> a(elements(ea)), b(elements(eb));
  for (std::size_t i = 0; i < a.size(); ++i) a[i] = double(i % 7) - 3.0;
  for (std::size_t i = 0; i < b.size(); ++i) b[i] = double(i % 5) - 2.0;
  const auto da = to_device(a);
  const auto db = to_device(b);
  const auto dd = to_device(std::vector<double>(elements(ed), 0.0));

  const auto ar = katal::make_ref(da.get(), katal::Dtype::F64, ea);
  const auto br = katal::make_ref(db.get(), katal::Dtype::F64, eb);
  const auto dr = katal::make_ref(dd.get(), katal::Dtype::F64, ed);
  const katal::Context context;
  const auto parsed = katal::Equation::parse(equation);
  katal::PlanOptions options;
  options.autotune = 4;
  const katal::Plan tuned =
      katal::make_plan(context, parsed, ar, br, dr, options);
  const katal::Plan plain = katal::make_plan(context, parsed, ar, br, dr);
  // Every candidate must fit the workspace the caller sized once.
  CHECK(tuned.workspace_size() >= plain.workspace_size());

  std::vector<double> want(elements(ed), 0.0);
  const auto ha = katal::make_ref(a.data(), katal::Dtype::F64, ea);
  const auto hb = katal::make_ref(b.data(), katal::Dtype::F64, eb);
  const auto hd = katal::make_ref(want.data(), katal::Dtype::F64, ed);
  const std::array<katal::TensorRef, 2> in{ha, hb};
  katal::test::reference_einsum<double>(parsed, 1.0, in, 0.0, hd);

  const katal::util::ScopedWorkspace<katal::CudaAsyncAllocator> scratch(
      {}, tuned.workspace_size(), {});
  // Past the candidates and onto the winner. Integer inputs keep every
  // candidate's sums exact, whatever order it adds in.
  for (int run = 0; run < 8; ++run) {
    tuned.execute(1.0, da.get(), db.get(), 0.0, dd.get(), dd.get(),
                  scratch.get());
    std::vector<double> d(elements(ed));
    REQUIRE(cudaMemcpy(d.data(), dd.get(), d.size() * sizeof(double),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (std::size_t i = 0; i < d.size(); ++i) REQUIRE(d[i] == want[i]);
  }
}

TEST_CASE("threads executing one autotuning plan all get it right", "[gpu]") {
  if (!have_gpu()) SKIP("no CUDA device");
  std::vector<double> a(elements(ea)), b(elements(eb));
  for (std::size_t i = 0; i < a.size(); ++i) a[i] = double(i % 3) - 1.0;
  for (std::size_t i = 0; i < b.size(); ++i) b[i] = double(i % 4) - 2.0;
  const auto da = to_device(a);
  const auto db = to_device(b);

  std::vector<double> want(elements(ed), 0.0);
  const auto ha = katal::make_ref(a.data(), katal::Dtype::F64, ea);
  const auto hb = katal::make_ref(b.data(), katal::Dtype::F64, eb);
  const auto hd = katal::make_ref(want.data(), katal::Dtype::F64, ed);
  const std::array<katal::TensorRef, 2> in{ha, hb};
  const auto parsed = katal::Equation::parse(equation);
  katal::test::reference_einsum<double>(parsed, 1.0, in, 0.0, hd);

  const katal::Context context;
  katal::PlanOptions options;
  options.autotune = 8;
  const auto ar = katal::make_ref(nullptr, katal::Dtype::F64, ea);
  const auto br = katal::make_ref(nullptr, katal::Dtype::F64, eb);
  const auto dr = katal::make_ref(nullptr, katal::Dtype::F64, ed);
  const katal::Plan plan =
      katal::make_plan(context, parsed, ar, br, dr, options);

  constexpr int threads = 4;
  std::vector<std::vector<double>> results(threads);
  // Catch2 assertions are not thread-safe, and an exception escaping a
  // thread terminates the process, so each worker hands its failure back.
  std::vector<std::exception_ptr> errors(threads);
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      try {
        cudaStream_t raw = nullptr;
        if (cudaStreamCreate(&raw) != cudaSuccess) return;
        const std::unique_ptr<CUstream_st, StreamDestroy> stream(raw);
        double* raw_d = nullptr;
        if (cudaMalloc(&raw_d, want.size() * sizeof(double)) != cudaSuccess)
          return;
        const std::unique_ptr<double, katal::test::DeviceFree> d(raw_d);
        std::vector<double> host(want.size());
        {
          const katal::util::ScopedWorkspace<katal::CudaAsyncAllocator> scratch(
              {}, plan.workspace_size(), stream.get());
          for (int run = 0; run < 6; ++run)
            plan.execute(1.0, da.get(), db.get(), 0.0, d.get(), d.get(),
                         scratch.get(), stream.get());
        }
        if (cudaMemcpyAsync(host.data(), d.get(), host.size() * sizeof(double),
                            cudaMemcpyDeviceToHost,
                            stream.get()) == cudaSuccess &&
            cudaStreamSynchronize(stream.get()) == cudaSuccess)
          results[t] = std::move(host);
      } catch (...) {
        errors[t] = std::current_exception();
      }
    });
  for (std::thread& t : pool) t.join();
  for (const std::exception_ptr& error : errors)
    if (error) std::rethrow_exception(error);
  for (const std::vector<double>& d : results) REQUIRE(d == want);
}

TEST_CASE("autotuning is refused where it cannot work", "[gpu]") {
  if (!have_gpu()) SKIP("no CUDA device");
  const auto ar = katal::make_ref(nullptr, katal::Dtype::F64, ea);
  const auto br = katal::make_ref(nullptr, katal::Dtype::F64, eb);
  const auto dr = katal::make_ref(nullptr, katal::Dtype::F64, ed);
  const auto parsed = katal::Equation::parse(equation);
  katal::PlanOptions options;
  options.autotune = 4;

  SECTION("with a fixed kernel rank") {
    const katal::Context context;
    options.kernel_rank = 0;
    CHECK(thrown_code([&] {
            katal::make_plan(context, parsed, ar, br, dr, options);
          }) == katal::Errc::UnsupportedPattern);
  }
  SECTION("with cuTENSOR's plan cache off") {
    katal::Config config;
    config.plan_cache_capacity = 0;
    const katal::Context context(config);
    CHECK(thrown_code([&] {
            katal::make_plan(context, parsed, ar, br, dr, options);
          }) == katal::Errc::UnsupportedPattern);
  }
}

TEST_CASE("operations other than contractions ignore autotune", "[gpu]") {
  if (!have_gpu()) SKIP("no CUDA device");
  const std::array<std::int64_t, 2> extent{4, 4};
  const auto t = katal::make_ref(nullptr, katal::Dtype::F64, extent);
  katal::Config config;
  config.plan_cache_capacity = 0;  // which a contraction would refuse
  const katal::Context context(config);
  katal::PlanOptions options;
  options.autotune = 4;
  CHECK_NOTHROW(katal::make_plan(context, katal::Equation::parse("ij->ji"), t,
                                 t, options));
}

TEST_CASE("cuTENSOR's plan cache survives in a file", "[gpu]") {
  if (!have_gpu()) SKIP("no CUDA device");
  const auto path =
      std::filesystem::temp_directory_path() /
      ("katal-plan-cache-" + std::to_string(std::random_device{}()));
  std::filesystem::remove(path);
  const auto ar = katal::make_ref(nullptr, katal::Dtype::F64, ea);
  const auto br = katal::make_ref(nullptr, katal::Dtype::F64, eb);
  const auto dr = katal::make_ref(nullptr, katal::Dtype::F64, ed);

  katal::Config config;
  config.plan_cache_file = path.string();
  {
    // A missing file is a first run, not an error.
    const katal::Context context(config);
    katal::make_plan(context, katal::Equation::parse(equation), ar, br, dr);
    katal::make_plan(context, katal::Equation::parse("ijab,cdab->ijcd"), ar, br,
                     dr);
  }
  REQUIRE(std::filesystem::exists(path));
  CHECK(std::filesystem::file_size(path) > 0);

  CHECK_NOTHROW(katal::Context(config));

  config.plan_cache_capacity = 1;
  CHECK(thrown_code([&] { katal::Context too_small(config); }) ==
        katal::Errc::CutensorError);
  std::filesystem::remove(path);
}

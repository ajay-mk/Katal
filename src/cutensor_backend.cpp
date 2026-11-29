#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "backend.hpp"
#include "cuda_status.hpp"
#include "cutensor_status.hpp"
#include "cutensor_types.hpp"
#include "log.hpp"
#include <enumstr.hpp>

namespace katal::backend {
namespace {

cutensorOperator_t to_cutensor(BinaryOp op) {
  switch (op) {
    case BinaryOp::Add:
      return CUTENSOR_OP_ADD;
    case BinaryOp::Multiply:
      return CUTENSOR_OP_MUL;
    case BinaryOp::Max:
      return CUTENSOR_OP_MAX;
    case BinaryOp::Min:
      return CUTENSOR_OP_MIN;
  }
  return CUTENSOR_OP_ADD;
}

cutensorOperator_t to_cutensor(UnaryOp op) {
  switch (op) {
    case UnaryOp::Identity:
      return CUTENSOR_OP_IDENTITY;
    case UnaryOp::Conj:
      return CUTENSOR_OP_CONJ;
    case UnaryOp::Neg:
      return CUTENSOR_OP_NEG;
    case UnaryOp::Abs:
      return CUTENSOR_OP_ABS;
    case UnaryOp::Sqrt:
      return CUTENSOR_OP_SQRT;
    case UnaryOp::Rcp:
      return CUTENSOR_OP_RCP;
    case UnaryOp::Exp:
      return CUTENSOR_OP_EXP;
    case UnaryOp::Log:
      return CUTENSOR_OP_LOG;
    case UnaryOp::Sin:
      return CUTENSOR_OP_SIN;
    case UnaryOp::Cos:
      return CUTENSOR_OP_COS;
    case UnaryOp::Tan:
      return CUTENSOR_OP_TAN;
    case UnaryOp::Sinh:
      return CUTENSOR_OP_SINH;
    case UnaryOp::Cosh:
      return CUTENSOR_OP_COSH;
    case UnaryOp::Tanh:
      return CUTENSOR_OP_TANH;
    case UnaryOp::Asin:
      return CUTENSOR_OP_ASIN;
    case UnaryOp::Acos:
      return CUTENSOR_OP_ACOS;
    case UnaryOp::Atan:
      return CUTENSOR_OP_ATAN;
    case UnaryOp::Asinh:
      return CUTENSOR_OP_ASINH;
    case UnaryOp::Acosh:
      return CUTENSOR_OP_ACOSH;
    case UnaryOp::Atanh:
      return CUTENSOR_OP_ATANH;
    case UnaryOp::Ceil:
      return CUTENSOR_OP_CEIL;
    case UnaryOp::Floor:
      return CUTENSOR_OP_FLOOR;
    case UnaryOp::Relu:
      return CUTENSOR_OP_RELU;
    case UnaryOp::Sigmoid:
      return CUTENSOR_OP_SIGMOID;
    case UnaryOp::Mish:
      return CUTENSOR_OP_MISH;
    case UnaryOp::Swish:
      return CUTENSOR_OP_SWISH;
    case UnaryOp::SoftPlus:
      return CUTENSOR_OP_SOFT_PLUS;
    case UnaryOp::SoftSign:
      return CUTENSOR_OP_SOFT_SIGN;
  }
  return CUTENSOR_OP_IDENTITY;
}

class CutensorKernel final : public Kernel {
 public:
  /// `tuning_cache` says whether cuTENSOR's plan cache is on, without which
  /// autotuning has nowhere to keep its timings.
  CutensorKernel(cutensorHandle_t handle, int device,
                 const Operation& operation, const PlanOptions& options,
                 bool tuning_cache)
      : CutensorKernel(handle, device, operation.equation) {
    const Operand& a = operation.inputs.at(0);
    const Operand& d = operation.output;
    describe(&desc_a_, a);
    describe(&desc_d_, d);
    const auto compute = util::to_compute(
        operation.compute, operation.precision, operation.equation);

    switch (operation.kind) {
      case OpKind::Contraction: {
        if (operation.inputs.size() != 2 && operation.inputs.size() != 3)
          throw Error(Errc::UnsupportedPattern, operation.equation,
                      "a contraction takes two or three inputs");
        const Operand& b = operation.inputs[1];
        describe(&desc_b_, b);
        if (operation.inputs.size() == 3) {
#if CUTENSOR_VERSION < 20200
          throw Error(Errc::UnsupportedPattern, operation.equation,
                      "a three-operand contraction needs cuTENSOR 2.2 or "
                      "newer, but Katal was built against " +
                          std::to_string(CUTENSOR_MAJOR) + "." +
                          std::to_string(CUTENSOR_MINOR));
#else
          const Operand& c = operation.inputs[2];
          describe(&desc_c_, c);
          // cuTENSOR requires E to share D's descriptor and modes for now,
          // which is how beta scales the output in place anyway.
          KATAL_CHECK(
              cutensorCreateContractionTrinary(
                  handle_, &op_, desc_a_, a.modes.data(), to_cutensor(a.op),
                  desc_b_, b.modes.data(), to_cutensor(b.op), desc_c_,
                  c.modes.data(), to_cutensor(c.op), desc_d_, d.modes.data(),
                  CUTENSOR_OP_IDENTITY, desc_d_, d.modes.data(), compute),
              equation_);
          trinary_ = true;
          break;
#endif
        }
        // C and D share a descriptor: beta scales the output in place.
        KATAL_CHECK(cutensorCreateContraction(
                        handle_, &op_, desc_a_, a.modes.data(),
                        to_cutensor(a.op), desc_b_, b.modes.data(),
                        to_cutensor(b.op), desc_d_, d.modes.data(),
                        CUTENSOR_OP_IDENTITY, desc_d_, d.modes.data(), compute),
                    equation_);
        break;
      }
      case OpKind::Reduction:
        // cuTENSOR's permutation entry point takes neither beta nor a
        // workspace, so a reduction covers permute, reduce and copy with one
        // code path: reducing over no modes is a permutation. A copy
        // therefore runs a reduction kernel rather than cudaMemcpyAsync.
        KATAL_CHECK(
            cutensorCreateReduction(
                handle_, &op_, desc_a_, a.modes.data(), to_cutensor(a.op),
                desc_d_, d.modes.data(), CUTENSOR_OP_IDENTITY, desc_d_,
                d.modes.data(), to_cutensor(operation.binary), compute),
            equation_);
        break;
      case OpKind::Elementwise: {
        if (operation.inputs.size() != 2)
          throw Error(Errc::UnsupportedPattern, operation.equation,
                      "an elementwise operation takes two inputs");
        const Operand& b = operation.inputs[1];
        describe(&desc_b_, b);
        // cuTENSOR's binary form requires C to share D's descriptor, which
        // would leave no input free to be permuted or broadcast on that side.
        // The trinary form frees both inputs, with D as C for the gamma term.
        KATAL_CHECK(
            cutensorCreateElementwiseTrinary(
                handle_, &op_, desc_a_, a.modes.data(), to_cutensor(a.op),
                desc_b_, b.modes.data(), to_cutensor(b.op), desc_d_,
                d.modes.data(), CUTENSOR_OP_IDENTITY, desc_d_, d.modes.data(),
                to_cutensor(operation.binary), CUTENSOR_OP_ADD, compute),
            equation_);
        break;
      }
      case OpKind::Permutation:
        KATAL_CHECK(cutensorCreatePermutation(handle_, &op_, desc_a_,
                                              a.modes.data(), to_cutensor(a.op),
                                              desc_d_, d.modes.data(), compute),
                    equation_);
        break;
    }
    kind_ = operation.kind;
    read_scalar_type();
    select_kernel(options, tuning_cache);
  }

  ~CutensorKernel() override {
    // cuTENSOR objects must be destroyed on the device they were made on,
    // and the caller may have another device current by now.
    util::ScopedDevice on_device(device_);
    if (plan_ != nullptr) cutensorDestroyPlan(plan_);
    for (cutensorPlan_t retired : retired_) cutensorDestroyPlan(retired);
    if (pref_ != nullptr) cutensorDestroyPlanPreference(pref_);
    if (op_ != nullptr) cutensorDestroyOperationDescriptor(op_);
    if (desc_d_ != nullptr) cutensorDestroyTensorDescriptor(desc_d_);
    if (desc_c_ != nullptr) cutensorDestroyTensorDescriptor(desc_c_);
    if (desc_b_ != nullptr) cutensorDestroyTensorDescriptor(desc_b_);
    if (desc_a_ != nullptr) cutensorDestroyTensorDescriptor(desc_a_);
  }

  std::uint64_t workspace_size() const noexcept override {
    return workspace_size_;
  }

  void run(std::span<const Scalar> scalars, std::span<const void* const> inputs,
           const void* c, void* d, Workspace workspace,
           StreamRef stream) const override {
    // Stack objects, so this path allocates nothing once any autotuning is
    // over.
    const util::ScalarBytes alpha_bytes(scalars[0], scalar_type_);
    const cutensorPlan_t plan = current_plan();
    if (kind_ == OpKind::Permutation) {
      KATAL_CHECK(cutensorPermute(handle_, plan, alpha_bytes.data(), inputs[0],
                                  d, stream.get()),
                  equation_);
      return;
    }
    const util::ScalarBytes beta_bytes(scalars[1], scalar_type_);
    switch (kind_) {
      case OpKind::Contraction:
        if (trinary_) {
#if CUTENSOR_VERSION >= 20200
          KATAL_CHECK(cutensorContractTrinary(
                          handle_, plan, alpha_bytes.data(), inputs[0],
                          inputs[1], inputs[2], beta_bytes.data(), c, d,
                          workspace.ptr, workspace.size, stream.get()),
                      equation_);
#endif
          return;
        }
        KATAL_CHECK(
            cutensorContract(handle_, plan, alpha_bytes.data(), inputs[0],
                             inputs[1], beta_bytes.data(), c, d, workspace.ptr,
                             workspace.size, stream.get()),
            equation_);
        return;
      case OpKind::Reduction:
        KATAL_CHECK(cutensorReduce(handle_, plan, alpha_bytes.data(), inputs[0],
                                   beta_bytes.data(), c, d, workspace.ptr,
                                   workspace.size, stream.get()),
                    equation_);
        return;
      case OpKind::Elementwise: {
        const util::ScalarBytes gamma_bytes(scalars[2], scalar_type_);
        KATAL_CHECK(
            cutensorElementwiseTrinaryExecute(
                handle_, plan, alpha_bytes.data(), inputs[0], beta_bytes.data(),
                inputs[1], gamma_bytes.data(), c, d, stream.get()),
            equation_);
        return;
      }
      case OpKind::Permutation:
        return;  // run above, since it takes no beta
    }
  }

 private:
  // Completing this delegated constructor first makes the destructor run if
  // setup in the public one throws after acquiring a descriptor.
  CutensorKernel(cutensorHandle_t handle, int device, std::string equation)
      : handle_(handle), device_(device), equation_(std::move(equation)) {}

  void describe(cutensorTensorDescriptor_t* desc, const Operand& operand) {
    KATAL_CHECK(cutensorCreateTensorDescriptor(
                    handle_, desc, static_cast<uint32_t>(operand.modes.size()),
                    operand.extent.data(), operand.stride.data(),
                    util::to_cutensor(operand.type), operand.alignment),
                equation_);
  }

  /// alpha and beta are passed in the operation's scalar type, which follows
  /// the compute type rather than the storage, so ask cuTENSOR for it. Checked
  /// here so that an inexpressible one fails planning, not every execute.
  void read_scalar_type() {
    cutensorDataType_t type{};
    KATAL_CHECK(cutensorOperationDescriptorGetAttribute(
                    handle_, op_, CUTENSOR_OPERATION_DESCRIPTOR_SCALAR_TYPE,
                    &type, sizeof(type)),
                equation_);
    scalar_type_ = util::from_cutensor(type);
    const util::ScalarBytes probe(1.0, scalar_type_);
  }

  /// The plan this execution runs. While autotuning, every execution after
  /// the first asks cuTENSOR for a new plan, which in incremental mode is its
  /// next candidate and, once all have been timed, the fastest; cuTENSOR
  /// times each candidate as it runs. Replaced plans are kept until the kernel
  /// is destroyed, since another thread may still be enqueueing with one.
  /// Once tuning is over this is one atomic load.
  cutensorPlan_t current_plan() const {
    if (retunes_left_.load(std::memory_order_acquire) == 0) return plan_;
    const std::lock_guard<std::mutex> lock(tune_mutex_);
    if (!ran_) {
      ran_ = true;
      return plan_;
    }
    const std::uint32_t left = retunes_left_.load(std::memory_order_relaxed);
    if (left == 0) return plan_;
    cutensorPlan_t next = nullptr;
    KATAL_CHECK(cutensorCreatePlan(handle_, &next, op_, pref_, tuning_limit_),
                equation_);
    try {
      retired_.push_back(plan_);
    } catch (...) {
      cutensorDestroyPlan(next);
      throw;
    }
    plan_ = next;
    retunes_left_.store(left - 1, std::memory_order_release);
    return plan_;
  }

  /// Plan preference, workspace estimate and kernel selection.
  void select_kernel(const PlanOptions& options, bool tuning_cache) {
    KATAL_CHECK(
        cutensorCreatePlanPreference(
            handle_, &pref_, util::to_cutensor(options.algo),
            options.jit ? CUTENSOR_JIT_MODE_DEFAULT : CUTENSOR_JIT_MODE_NONE),
        equation_);

    const bool tune = options.autotune != 0 && kind_ == OpKind::Contraction;
    if (tune) {
      if (options.kernel_rank)
        throw Error(Errc::UnsupportedPattern, equation_,
                    "autotune cannot be combined with kernel_rank, which "
                    "fixes the kernel");
      if (!tuning_cache)
        throw Error(Errc::UnsupportedPattern, equation_,
                    "autotune needs cuTENSOR's plan cache, but "
                    "plan_cache_capacity is 0");
      const cutensorAutotuneMode_t mode = CUTENSOR_AUTOTUNE_MODE_INCREMENTAL;
      KATAL_CHECK(cutensorPlanPreferenceSetAttribute(
                      handle_, pref_, CUTENSOR_PLAN_PREFERENCE_AUTOTUNE_MODE,
                      &mode, sizeof(mode)),
                  equation_);
      const auto count = static_cast<int32_t>(std::min<uint32_t>(
          options.autotune, std::numeric_limits<int32_t>::max()));
      KATAL_CHECK(
          cutensorPlanPreferenceSetAttribute(
              handle_, pref_, CUTENSOR_PLAN_PREFERENCE_INCREMENTAL_COUNT,
              &count, sizeof(count)),
          equation_);
    }

    if (options.kernel_rank) {
      const int32_t rank = *options.kernel_rank;
      KATAL_CHECK(cutensorPlanPreferenceSetAttribute(
                      handle_, pref_, CUTENSOR_PLAN_PREFERENCE_KERNEL_RANK,
                      &rank, sizeof(rank)),
                  equation_);
    }

    uint64_t estimate = 0;
    KATAL_CHECK(cutensorEstimateWorkspaceSize(
                    handle_, op_, pref_, util::to_cutensor(options.workspace),
                    &estimate),
                equation_);
    const uint64_t limit =
        options.workspace_limit != 0 ? options.workspace_limit : estimate;
    KATAL_CHECK(cutensorCreatePlan(handle_, &plan_, op_, pref_, limit),
                equation_);

    // The estimate above is what planning was allowed to assume. Ask the plan
    // what it actually needs, so a caller does not over-allocate.
    KATAL_CHECK(cutensorPlanGetAttribute(
                    handle_, plan_, CUTENSOR_PLAN_REQUIRED_WORKSPACE,
                    &workspace_size_, sizeof(workspace_size_)),
                equation_);

    // Each candidate may need a different amount, up to the limit planning
    // was given, and the caller sizes its workspace once.
    if (tune) {
      tuning_limit_ = limit;
      workspace_size_ = limit;
      retired_.reserve(std::min<uint32_t>(options.autotune, 64));
      retunes_left_.store(options.autotune, std::memory_order_release);
    }
  }

  cutensorHandle_t handle_ = nullptr;
  int device_ = 0;
  std::string equation_;
  OpKind kind_ = OpKind::Contraction;
  /// A contraction of three inputs rather than two.
  bool trinary_ = false;
  cutensorTensorDescriptor_t desc_a_ = nullptr;
  cutensorTensorDescriptor_t desc_b_ = nullptr;
  /// The third input of a three-operand contraction.
  cutensorTensorDescriptor_t desc_c_ = nullptr;
  cutensorTensorDescriptor_t desc_d_ = nullptr;
  cutensorOperationDescriptor_t op_ = nullptr;
  cutensorPlanPreference_t pref_ = nullptr;
  /// Replaced only while autotuning, under tune_mutex_.
  mutable cutensorPlan_t plan_ = nullptr;
  uint64_t workspace_size_ = 0;
  /// Autotuning state: the plans still to be asked for, whether the first
  /// execution has happened, the plans replaced so far and the workspace
  /// each new plan may use. retunes_left_ is 0 for a plan that does not tune.
  mutable std::atomic<std::uint32_t> retunes_left_{0};
  mutable std::mutex tune_mutex_;
  mutable bool ran_ = false;
  mutable std::vector<cutensorPlan_t> retired_;
  uint64_t tuning_limit_ = 0;
  Dtype scalar_type_ = Dtype::F64;
};

class CutensorBackend final : public Backend {
 public:
  explicit CutensorBackend(const Config& config) {
    KATAL_CHECK(cutensorCreate(&handle_), "");
    std::unique_ptr<std::remove_pointer_t<cutensorHandle_t>,
                    decltype(&cutensorDestroy)>
        guard(handle_, &cutensorDestroy);
    if (config.plan_cache_capacity >= 0)
      KATAL_CHECK(
          cutensorHandleResizePlanCache(
              handle_, static_cast<uint32_t>(config.plan_cache_capacity)),
          "");
    KATAL_CHECK_CUDA(cudaGetDevice(&device_), "");
    int major = 0;
    int minor = 0;
    KATAL_CHECK_CUDA(cudaDeviceGetAttribute(
                         &major, cudaDevAttrComputeCapabilityMajor, device_),
                     "");
    KATAL_CHECK_CUDA(cudaDeviceGetAttribute(
                         &minor, cudaDevAttrComputeCapabilityMinor, device_),
                     "");
    compute_capability_ = major * 10 + minor;
    tuning_cache_ = config.plan_cache_capacity != 0;
    if (tuning_cache_ && !config.plan_cache_file.empty()) {
      plan_cache_file_ = config.plan_cache_file;
      read_plan_cache();
    }
    handle_ = guard.release();
  }

  // Destructors are noexcept and swallow errors; there is nothing useful to do
  // with a failure here.
  ~CutensorBackend() override {
    if (handle_ == nullptr) return;
    util::ScopedDevice on_device(device_);
    if (!plan_cache_file_.empty()) {
      const cutensorStatus_t status =
          cutensorHandleWritePlanCacheToFile(handle_, plan_cache_file_.c_str());
      if (status != CUTENSOR_STATUS_SUCCESS)
        KATAL_LOG("plan_cache.write_failed file="
                  << util::log_quote(plan_cache_file_)
                  << " status=" << cutensorGetErrorString(status));
    }
    cutensorDestroy(handle_);
  }

  int device() const noexcept override { return device_; }

  /// The handle and every descriptor belong to the device the backend was
  /// built on; handing them to another device's stream is undefined.
  /// cudaGetDevice is a host-side read, so this costs the hot path little.
  void check_device(std::string_view equation,
                    std::string_view owner) const override {
    int current = 0;
    KATAL_CHECK_CUDA(cudaGetDevice(&current), equation);
    if (current != device_)
      throw Error(Errc::CudaError, equation,
                  "this " + std::string(owner) + " belongs to device " +
                      std::to_string(device_) + " but device " +
                      std::to_string(current) + " is current");
  }

  std::unique_ptr<Kernel> plan(const Operation& operation,
                               const PlanOptions& options) const override {
    const int needed = util::min_compute_capability(operation.precision);
    if (compute_capability_ < needed)
      throw Error(Errc::UnsupportedPattern, operation.equation,
                  "precision " + enumstr::to_string(operation.precision) +
                      " needs compute capability " +
                      std::to_string(needed / 10) + "." +
                      std::to_string(needed % 10) + " or newer, but device " +
                      std::to_string(device_) + " has " +
                      std::to_string(compute_capability_ / 10) + "." +
                      std::to_string(compute_capability_ % 10));
    return std::make_unique<CutensorKernel>(handle_, device_, operation,
                                            options, tuning_cache_);
  }

 private:
  /// A missing file is a first run, and one cuTENSOR calls invalid was
  /// written by another cuTENSOR, CUDA or GPU: both start from an empty
  /// cache, which the destructor then writes over the file.
  void read_plan_cache() {
    std::error_code error;
    if (!std::filesystem::exists(plan_cache_file_, error)) return;
    uint32_t lines = 0;
    const cutensorStatus_t status = cutensorHandleReadPlanCacheFromFile(
        handle_, plan_cache_file_.c_str(), &lines);
    if (status == CUTENSOR_STATUS_INVALID_VALUE) return;
    if (status == CUTENSOR_STATUS_INSUFFICIENT_WORKSPACE)
      throw Error(Errc::CutensorError, "",
                  "the plan cache in " + plan_cache_file_ + " holds " +
                      std::to_string(lines) +
                      " entries, more than plan_cache_capacity");
    KATAL_CHECK(status, "");
  }

  cutensorHandle_t handle_ = nullptr;
  int device_ = 0;
  int compute_capability_ = 0;
  std::string plan_cache_file_;
  bool tuning_cache_ = true;
};

}  // namespace

std::unique_ptr<Backend> make_cutensor_backend(const Config& config) {
  return std::make_unique<CutensorBackend>(config);
}

}  // namespace katal::backend

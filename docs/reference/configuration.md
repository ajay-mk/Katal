# Configuration

## CMake options

| Option | Default | Effect |
| --- | --- | --- |
| `KATAL_BUILD_TESTS` | `ON` | build the test executables |
| `KATAL_BUILD_BENCHMARKS` | `OFF` | build the GPU timing drivers in `bench/` |
| `KATAL_ENABLE_LOGGING` | `OFF` | compile cache and planning [diagnostics](diagnostics.md) into the GPU backend |
| `KATAL_MAX_RANK` | `12` | largest describable tensor rank |
| `KATAL_ASSERT_BEHAVIOR` | empty | what a failed internal [assertion](errors.md#assertions) does: `THROW`, `ABORT` or `IGNORE`; empty picks `IGNORE` for `Release` and `MinSizeRel` and `ABORT` otherwise |
| `KATAL_WARNINGS_AS_ERRORS` | `OFF` | treat compiler warnings in Katal's own targets as errors; CI turns it on |
| `CMAKE_CXX_STANDARD` | `23` | the standard Katal builds itself with when it is the top-level project; Katal requires only `20`, which is also all it asks of a consumer |
| `KATAL_CUTENSOR_ROOT` | empty | cuTENSOR install root; `$CUTENSOR_ROOT` and an NVHPC tree under `$NVHPC` are also searched |

Katal's own targets always build with `-Wall -Wextra -Wpedantic` (`/W4` on
MSVC). These flags are private and never reach a consumer of `Katal::katal`.

## Context configuration

`katal::Config` is read once, when a context is built, whether by
`Context(config)`, `initialize(config)` or `Runtime(config)`:

| Field | Default | Meaning |
| --- | --- | --- |
| `plan_cache_entries` | `4096` | plans Katal keeps by equation and shape; `0` disables the cache, and a full cache evicts the least recently used plan |
| `plan_cache_capacity` | `256` | entries in cuTENSOR's own kernel-selection cache; `0` disables it and a negative value keeps cuTENSOR's default of 64 |
| `plan_cache_file` | empty | a file that keeps cuTENSOR's plan cache, and so any [autotuning](#autotuning), across runs; experimental |
| `plan_options` | `{}` | the `PlanOptions` that `einsum`, the other one-shot calls and `cached_plan` use unless a call passes its own |

## Plan options

`katal::PlanOptions` says how to plan, as opposed to what to compute:

| Field | Default | Meaning |
| --- | --- | --- |
| `compute` | unset | accumulation type; unset follows the output, with F16 and BF16 accumulating in F32 |
| `precision` | `Native` | a tensor-core mode (`Tf32`, `Tf32x3`, `Bf16x9`, `F16x4`, `Int8x8`) for contractions only; see [data types](tensors.md#data-types) |
| `workspace_limit` | `0` | cap on scratch bytes, including inputs summed ahead of a contraction; `0` takes what `workspace` suggests |
| `workspace` | `Default` | cuTENSOR's workspace preference: `Min`, `Default` or `Max` |
| `algo` | `Default` | cuTENSOR's algorithm choice: `Default`, `DefaultPatient`, `Gett`, `Tgett` or `Ttgt` |
| `kernel_rank` | unset | pick the n-th best kernel by cuTENSOR's model, `0` being its first choice |
| `jit` | `false` | let cuTENSOR compile a kernel for this exact problem; costs seconds at plan time, Ampere and newer |
| `autotune` | `0` | time up to this many of cuTENSOR's candidate kernels, one per execution, and keep the fastest; contractions only, experimental, see [autotuning](#autotuning) |

A call that takes `std::optional<PlanOptions>` uses the context's
`plan_options` when it is left empty. `make_plan` takes a plain
`PlanOptions`, defaulting to `PlanOptions{}`, and does not inherit the
context's policy.

## Autotuning

!!! warning "Experimental"
    `autotune` and `plan_cache_file` may change or be removed. Whether tuning
    beats cuTENSOR's own choice on real workloads has not been measured yet.

cuTENSOR picks a contraction kernel from its own performance model. With
`autotune` set to `n`, a plan instead runs one of cuTENSOR's candidate kernels
on each of its first `n` executions, timing each, and from execution `n + 1`
on runs the fastest. The search happens where the plan is executed, so a
hoisted `Plan` and one from `cached_plan` or `einsum` both tune, and set once
on the context's `plan_options` it covers every contraction.

cuTENSOR keeps the timings in its own plan cache, which is why tuning needs
`plan_cache_capacity` above `0`, and why plans that share a problem also share
its tuning. Give the cache room for every contraction being tuned: one that is
evicted starts over.

Tuning is lost with the context unless `plan_cache_file` names a file to keep
it in. The file is read when the context is built, if it exists, and written
when the context is destroyed, which for the default context means
`finalize`; a run that never finalizes never writes it. A later run then
starts with every tuned contraction already settled. A file written by
another cuTENSOR, CUDA or GPU is ignored and overwritten, and one holding
more entries than `plan_cache_capacity` throws `Errc::CutensorError`.

Tuning costs something while it runs:

- the candidates can be slower than cuTENSOR's first choice;
- each execution during tuning creates a new cuTENSOR plan;
- a tuning plan's `workspace_size` is cuTENSOR's estimate, which covers every
  candidate and may exceed what the winner needs;
- results are not bitwise reproducible across candidates.

`autotune` cannot be combined with `kernel_rank`, which fixes the kernel;
asking for both, or for tuning with cuTENSOR's plan cache off, throws
`Errc::UnsupportedPattern` at plan time.

# Bring your own memory

Tensor storage and the scratch a call needs are separate. Each can come from
Katal's defaults or from you.

## Pass your own device buffers

Any device pointer can be an operand. Describe it with `make_ref`:

```cpp
const std::int64_t extent[] = {m, n};
auto a = katal::make_ref(device_ptr, katal::Dtype::F64, extent);
```

`make_ref` describes the buffer as column-major, the same as `Tensor`
storage, unless you pass `katal::Layout::RowMajor` as a fourth argument. Pass
it for C-ordered data, such as a NumPy array or a C array copied to the
device. The data must stay alive until the GPU work that reads it is
done, and the `extent` array as long as the reference is used.

## Use managed memory for a tensor

`katal::Tensor<>` uses pooled device memory. To make a tensor the CPU can
also address, use CUDA managed memory instead:

```cpp
#include <katal/tensor.hpp>

katal::Tensor<katal::ManagedAllocator<std::byte>> a(katal::Dtype::F64,
                                                    {64, 64});
```

The allocator uses the default CUDA stream unless you give it another one:

```cpp
using Managed = katal::ManagedAllocator<std::byte>;
katal::Tensor<Managed> a(katal::Dtype::F64, {64, 64}, Managed(stream));
```

Then:

- Use that stream for every GPU use of the tensor, and keep the stream alive
  longer than the storage.
- Wait for GPU work before reading or writing the data on the CPU, and finish
  CPU writes before submitting GPU work.

Managed memory is not pooled, and it does not change the workspace a call
allocates. That still comes from the call's workspace allocator.

`examples/tensor_storage.cpp` runs the same matrix product with both
allocators; see [run the examples](build.md#run-the-examples).

## Use your own workspace allocator

By default, each call allocates the scratch its plan needs with
`cudaMallocAsync` and frees it with `cudaFreeAsync`, ordered on the call's
stream. To draw scratch from a pool you already manage, give Katal an
allocator for it.

### Write the allocator

Any type that models `katal::WorkspaceAllocator` works. It needs two members:

```cpp
struct PoolAllocator {
  MyPool* pool;  // a handle, not the pool itself

  katal::Workspace allocate(std::uint64_t bytes,
                            katal::StreamRef stream) const {
    return {pool->allocate(bytes, stream.get()), bytes};
  }
  void deallocate(katal::Workspace w, katal::StreamRef stream) const noexcept {
    pool->free(w.ptr, stream.get());
  }
};
```

- `allocate` returns a `Workspace`: device memory of at least `bytes`, and
  its size.
- `deallocate` is called as soon as the work is queued, not when it has
  run, so it must be stream-ordered: the memory must not be reused until
  `stream` reaches that point (as `cudaFreeAsync` does), or it must
  synchronize first. The same holds for a workspace you pass to a hoisted
  plan yourself.
- `deallocate` must not throw. It also runs while an exception unwinds.
- The allocator is taken by value, so make it a cheap handle to the pool.
- A plan that sums a label out of one input before a contraction keeps that
  input in its workspace and needs it aligned to 256 bytes.

This is the order of events for one call:

<figure class="kd">
<div class="kd-scroll" tabindex="0" role="region" aria-label="Diagram: when a workspace can be reused">
<div class="kd-time">
  <div class="kd-time__axis">time</div>
  <div class="kd-mark"></div>

  <div class="kd-lane" style="grid-row: 2">Host</div>
  <div class="kd-event" style="grid-row: 2; grid-column: 2"><code>allocate</code></div>
  <div class="kd-event" style="grid-row: 2; grid-column: 3">queue the kernels</div>
  <div class="kd-event" style="grid-row: 2; grid-column: 4"><code>deallocate</code></div>
  <div class="kd-event" style="grid-row: 2; grid-column: 5">call returns</div>

  <div class="kd-lane" style="grid-row: 3">Stream</div>
  <div class="kd-span kd-span--idle" style="grid-row: 3; grid-column: 2 / 4">earlier work</div>
  <div class="kd-span kd-span--busy" style="grid-row: 3; grid-column: 4 / 7">the kernels use the workspace</div>

  <div class="kd-lane" style="grid-row: 4">Workspace</div>
  <div class="kd-span kd-span--held" style="grid-row: 4; grid-column: 2 / 4">handed out</div>
  <div class="kd-span kd-span--unsafe" style="grid-row: 4; grid-column: 4 / 7">returned to the pool, still in use: do not reuse</div>
  <div class="kd-span kd-span--free" style="grid-row: 4; grid-column: 7 / 8">safe to reuse</div>
</div>
</div>
<figcaption>One call with your allocator. <code>deallocate</code> can run before the kernels have finished, so the pool must wait until the stream reaches the dashed line before reusing the memory.</figcaption>
</figure>

### Pass it to a call

The allocator is the last argument of every call:

```cpp
katal::einsum("ij,jk->ik", 1.0, a, b, 0.0, d, {}, stream,
              katal::default_context(), PoolAllocator{&pool});
```

For a [hoisted plan](hoist-a-plan.md), allocate `plan.workspace_size()`
bytes yourself, wrap them in a `katal::Workspace`, and pass that to
`execute`.

## Cap the workspace with a memory limit

A contraction of several tensors along a
[path](../reference/equations.md#contraction-paths) keeps its intermediates
in the workspace, and for a large term they can outgrow everything else. To
put a ceiling on every plan a context builds, set `memory_limit` when you
create it:

```cpp
katal::Config config;
config.memory_limit = std::uint64_t{2} << 30;  // 2 GiB of workspace at most
katal::initialize(config);
```

Plans then never ask for more than that:

- A path plan whose intermediates do not fit slices them, running its steps
  once per slice. It uses more time instead of more memory; check
  `plan.passes()` to see whether a plan was sliced.
- Every other plan picks kernels that fit, as with
  `PlanOptions::workspace_limit`.
- No call can raise the limit. A call's own `workspace_limit` can only lower
  it for that call.
- Planning throws `WorkspaceTooSmall` when nothing fits.

The limit counts the workspace only. Your tensors are not counted, so leave
room for them when you choose it.

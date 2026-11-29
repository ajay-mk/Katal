# Equations

Katal takes einsum equations in NumPy's notation: comma-separated operands,
then optionally `->` and the result. `"ijab,abcd->ijcd"` contracts `a` and `b`.
This page covers the notation and what each equation computes; the calls
that take an equation are on [operations](operations.md).

## Grammar

- **Labels are single bytes.** Any byte other than `,`, `-`, `>` and ASCII
  whitespace is a label, so `"ij"` is two modes and `"ab"` is not one.
- **ASCII whitespace is ignored**, newlines included, so an equation may be
  spaced out or split across lines in a raw string. The arrow itself must be
  written `->`: `- >` is a `ParseError`.
- **Each operand and the result has at most `katal::max_rank` labels** (12 by
  default, set with `-DKATAL_MAX_RANK`). The equation as a whole may use more
  distinct labels than that.
- An empty operand, a second `->`, or `-` or `>` inside a label is a
  `ParseError`.

## The implicit result

Without `->`, the result is the labels that appear exactly once across the
operands, **sorted by byte value**, as NumPy and PyTorch do:

| Equation | Result | Lowers to                     |
|----------|--------|-------------------------------|
| `ij,jk`  | `ik`   | contraction over `j`          |
| `kj,ji`  | `ik`   | contraction, not `ki`         |
| `ba`     | `ab`   | transpose, not a copy         |
| `ba,AB`  | `ABab` | outer product; upper case first |

Write `->` whenever the result's mode order matters to you; it is never
inferred differently from what is written.

## What each equation lowers to

| Operands | Pattern                                   | Classification |
|----------|-------------------------------------------|----------------|
| two or more, with a path | pairwise contractions in a given order | [path](#contraction-paths) |
| three    | labels shared by two or three inputs      | three-operand contraction |
| two      | contracted, batch and free labels         | contraction   |
| one      | result drops labels                       | reduction     |
| one      | result reorders labels                    | permutation   |
| one      | result equals the operand                 | copy          |

## Diagonals and traces

A label repeated within one input reads that input along its diagonal:
`"ii->"` is a trace, `"ii->i"` the diagonal, and `"iij,jk->ik"` contracts
the diagonal of the first input. Katal merges the repeats into one mode whose
stride is the sum of theirs, so no copy is made. The repeats must have equal
extents.

## Labels summed out of one input

With two or three operands, a label in one input alone (in no other input
and not in the result) is summed out of that input first: `"ijk,kl->il"`
sums `j` out of the first input, then contracts `k`.

- The plan runs one reduction per affected input before the contraction:
  two kernels, or three when both inputs have such labels, as in
  `"ijk,kml->il"`, and up to four with three operands.
- The summed input is kept in the plan's workspace, so `workspace_size()` is
  nonzero and the workspace must be aligned to 256 bytes, which
  `cudaMallocAsync` and the default allocator give.
- `PlanOptions::workspace_limit` counts the summed input too. A limit too
  small to hold it is `WorkspaceTooSmall` when the plan is built.
- The summed input is stored in the input's own type and summed in that
  type's default compute type, whatever `PlanOptions::compute` asks of the
  contraction. For F16 and BF16 the partial sums are rounded to half
  precision before the contraction reads them.

## What is rejected

Katal rejects these with `UnsupportedPattern`, naming the labels responsible:

- a label repeated in the result (writing a diagonal),
- in einsum, a result label that appears in no input (broadcasting; use
  [elementwise operations](operations.md#elementwise-operations) or
  [permute](operations.md#permutations) for that).

## Three operands

Three operands, as in `"ij,jk,kl->il"`, run as one cuTENSOR trinary
contraction (cuTENSOR 2.2 or newer; older versions refuse it with
`UnsupportedPattern`), `e = alpha * A.B.C + beta * d`, with no intermediate tensor in
memory. Katal does not choose a pairwise order or fall back to two
contractions: a pattern or type the trinary kernel does not support is
`UnsupportedPattern` when the plan is built, as is an equation that sums
or repeats more than `katal::max_rank` labels across the three inputs.

Four or more operands need a [contraction path](#contraction-paths); without
one they are `UnsupportedPattern`.

## Contraction paths

The path form of `make_plan`, `cached_plan` and `einsum` takes any number of
inputs and contracts them two at a time, in an order you give:

```cpp
// d[i][j][a][b] = sum_klcd t[i][j][c][d] * v[k][l][c][d] * t1[k][a] * t1[l][b]
const std::array<katal::ConstTensorRef, 4> in{t2, v, t1, t1};
const std::vector<katal::PathPair> path{{0, 1}, {1, 2}, {0, 1}};
katal::einsum("ijcd,klcd,ka,lb->ijab", 1.0, in, 0.0, d, path);
```

- The path is in opt_einsum's format: each pair names two positions in the
  current list of operands, both are removed, and their result is appended.
  Here `"ijcd,klcd->ijkl"` comes first, then `"lb,ijkl->bijk"` and
  `"ka,bijk->ijab"`. An empty path contracts left to right. Katal does not
  search for a path; SeQuant and opt_einsum both produce one.
- Each step is a two-operand plan, so everything above about two operands
  applies to it, and a bad step is refused naming the step.
- An intermediate keeps the labels a later step or the result still needs and
  sums the rest. Intermediates live in the plan's workspace, in the output's
  type, and two that are never needed at once share bytes, so the workspace
  must be aligned to 256 bytes.
- Three inputs given this way run as two steps, not as the trinary kernel.
- The plan's `execute` takes the input pointers as a span; the two- and
  three-operand forms of `execute` also work when the counts match.

### Slicing to fit a memory limit

When `Config::memory_limit` or `PlanOptions::workspace_limit` is set and the
intermediates do not fit it, the plan slices them. It picks up to four labels
and runs its steps once per slice of their values, on that slice alone. A
slice along a label the result keeps writes its own block of `d`; a slice
along a summed label adds into `d`, so only the first pass applies `beta`.

- Slicing costs recomputation: a step that lacks a sliced label repeats all of
  its work on each pass along it. The labels are chosen greedily, each time
  taking the one that lowers the peak for the fewest total multiply-adds.
- `Plan::passes()` says how many passes a plan takes, and the
  [diagnostics](diagnostics.md) log it as `passes=`. `workspace_size()` stays
  at or under the limit, the steps' own kernel scratch included.
- A limit no slicing fits is `WorkspaceTooSmall` when the plan is built.
- Only the intermediates are sliced. Inputs and the output are your memory and
  are not counted.

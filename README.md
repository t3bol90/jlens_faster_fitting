# jlens-faster-fitting

A drop-in replacement for `jlens.fitting.jacobian_for_prompt`. The reference
launches every kernel of every backward pass from the host; this captures one
pass as a CUDA graph and replays it. Same arithmetic, same reduction order,
bitwise identical Jacobians.

Fitting the [Jacobian lens](https://github.com/anthropics/jacobian-lens) costs
one forward pass and `ceil(d_model / dim_batch)` backward passes per prompt (256
backwards for a 4096-wide model at `dim_batch = 16`). Each backward is a long
tail of very small kernels, so the loop is launch bound: the GPU drains faster
than the host can refill it.

## Install

`jlens` is not on PyPI, so install it from source first:

```bash
pip install git+https://github.com/anthropics/jacobian-lens
pip install jlens-faster-fitting
```

## Usage

`jlens.fit` resolves `jacobian_for_prompt` as a module global at call time, so
one call redirects the whole fitting loop, including checkpointing, resume and
`merge`.

```python
import jlens
import jlens_faster_fitting

jlens_faster_fitting.enable()

model = jlens.from_hf(hf_model, tokenizer)
lens = jlens.fit(model, prompts, dim_batch=16)
```

If you would rather not patch a module global for the life of the process, scope
it to a block:

```python
from jlens_faster_fitting import patched

with patched():
    lens = jlens.fit(model, prompts, dim_batch=16)
```

Or skip `jlens.fit` and call it directly. The signature matches the reference,
plus a `cuda_graph` flag:

```python
from jlens_faster_fitting import jacobian_for_prompt

jacobians, seq_len, n_valid = jacobian_for_prompt(
    model, prompt, source_layers=[0, 1, 2], dim_batch=16
)
```

It composes with upstream's per-block `torch.compile`, and you want both:

```python
model = jlens.from_hf(hf_model, tokenizer, compile=True)
```

## How it works

Two changes, neither of which touches the arithmetic:

1. Per-layer Jacobians accumulate in fp32 buffers on the device, and the
   valid-position indices are moved there once and reused by every pass. The
   reference copies each pass's rows back to the host inside the loop
   (`rows.cpu()`), roughly 8k blocking device-to-host copies per prompt for a
   31-layer fit.

2. The per-pass work is captured once as a CUDA graph and replayed. The
   cotangent scatter, `autograd.grad` through the retained graph, and the row
   reduction all go into the capture; a replay enqueues the entire pass as one
   unit.

On its own, device accumulation is worth about 2.5% of wall clock, which is what
profiling attributes to the device-to-host syncs. It earns its place by
unblocking the second change. A host sync cannot appear inside a captured region,
so `rows.cpu()` has to go before anything can be captured at all.

Three details make the capture legal. Autograd replays each backward node on the
stream its forward op ran on, so the entire prompt (forward included) runs on the
side stream that is captured. The pass offset lives in a device scalar consumed
by device-side indexing, because a scalar fill inside a captured region cannot
come from a host value. And pass 0 runs twice before capture, once to let cuBLAS
pick algorithms and once to reach steady state.

Replay therefore executes the identical kernel sequence on identical inputs, so
every bit of the resulting Jacobian matches the reference.

## When it declines to capture

Falls back to the eager loop, quietly, and still returns identical numbers:

- no CUDA available, or `cuda_graph=False`
- fewer than three passes, where two warmups plus a capture cost more than they save
- recorded activations spread across more than one device
- `dim_batch` does not divide `d_model`, so the final pass is ragged

If capture is attempted and fails, it logs a warning and reruns eagerly.

## Benchmarks

Qwen3.5-9B (bf16), 31 source layers, `dim_batch = 16`, `max_seq_len = 128`, one
H100-80GB. Rows are cumulative: each adds to the one above.

| implementation | s/prompt |
|---|---|
| `jlens.fitting` reference | 89.8 |
| + this package (device accumulation + graphed pass loop) | 76.9 |
| + upstream `from_hf(compile=True)` | 28.4 |

On its own this package measured 1.17× faster. The larger win comes from
combining it with upstream per-block `torch.compile`. This benchmark did not
isolate `compile` without the graphed loop, so it cannot attribute the 76.9 →
28.4 drop between the two changes. The combined setup reduced one downstream
10-prompt fitting run from 914s to 302s, including generation and checkpointing.

### The attention backward is a different axis

This package makes the passes cheaper to *enqueue*. Each individual backward
still costs what it always did. On the model these numbers come from, the loop is
launch bound in the first place because a linear-attention backward falls back to
torch and emits millions of tiny kernels.

Replacing that kernel attacks the same bottleneck from the other side. In the
same harness, `flash-linear-attention` 0.5.2 with its tilelang backward measured
25.5 s/prompt, beating the 28.4 above.

That is a dependency swap, so it stays out of this package. It was also
environment-sensitive. Version 0.5.1's backward failed on Hopper with Triton ≥ 3.4
([fla#640](https://github.com/fla-org/flash-linear-attention/issues/640)), and
the suggested tilelang backend crashed in TVM FFI in this harness. Treat 25.5 as
a measurement from one machine.

## Tests

```bash
pytest
```

`tests/test_identity.py` pins bitwise identity against `jlens.fitting` on a tiny
CPU model, across `dim_batch` values that do and do not divide `d_model`.
`tests/test_cuda_graph.py` covers the capture path and skips without CUDA, so a
green CPU run says nothing about it.

## License

Apache-2.0. Original work in this repository is Copyright 2026 Toan Doan.

Portions are derived or vendored from
[anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens),
Copyright 2026 Anthropic PBC. See `NOTICE`.

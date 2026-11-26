# TEAL activation sparsity

<!-- technique-info: teal -->

<!-- test-substitute: TealConfig\(sparsity=0\.4, => TealConfig(sparsity=0.4, layers=(1,), greedy_step=0.2, -->

TEAL [@liu2025teal] zeroes the entries with `|x| < t` of the input `x` of every linear map in the decoder layers,
with no training. The thresholds `t` come from the magnitude distribution of the base model's inputs on calibration
tokens. `sparsity` is the parameter-weighted mean fraction of zeroed inputs, which is the fraction of weight columns
a sparse matrix-vector kernel skips. `allocation="greedy"` runs TEAL's block-wise greedy search, which repeatedly
raises the sparsity of the map whose raise adds least to the layer's output error until the layer reaches the
target. `"uniform"` gives every map the target level. The result is lossy.

The backend replaces the `forward` of every sparsified map and stores its weight transposed behind the usual `[out, in]`
parameter, and `detach()` restores both. The default backend `auto` runs TEAL's sparse matrix-vector kernel in Triton,
which reads only the weight columns of nonzero inputs, on a CUDA GPU (see [Kernels](#kernels)). It needs CUDA, Triton
and bfloat16 or float16 weights, and raises `ConfigError` when it attaches otherwise, naming every map the kernel cannot
serve and why, before any calibration batch is read. There is no dense fallback, since a dense matmul with zeroed inputs
would give TEAL's outputs without its saving. `backend="triton"` runs the same kernel with heuristic launch parameters,
and `backend="triton_autotune"` times them per map shape. `prefill` chooses which calls are sparsified. By default,
prefill and the exact passes of speculative decoding stay dense and only decoding and draft steps are sparsified.

## Setup

--8<-- "docs/snippets/setup.md"

--8<-- "docs/snippets/data.md"

A perplexity forward is a multi-token call outside decoding, which the default `prefill="dense"` leaves dense. TEAL
measures perplexity with `prefill="second_half"`, which sparsifies the second half of every sequence:

```python
from economize.train import fixed_windows

windows = fixed_windows("val.bin", 64, 1024).cuda()


@torch.no_grad()
def perplexity(model, windows):
    return torch.stack([model(w[None], labels=w[None]).loss for w in windows]).float().mean().exp().item()


dense_ppl = perplexity(base, windows)
```

## Quick start

```python
from economize.techniques.sparsity import TealConfig

config = TealConfig(sparsity=0.4, prefill="second_half")
model = economize.apply(base, config, calibration=calibration)

summary = model.techniques["teal"].summary
print(summary["maps"], summary["model_sparsity"])     # sparsified maps, calibrated sparsity
print(dense_ppl, perplexity(model, windows))
print(model.simulations())
```

`measure_sparsity` counts the zeros that the sparsified maps actually multiply while a function runs. It counts
every token of every call, so the measured value depends on `prefill` and on the length of the prompt:

```python
from economize.techniques.sparsity import measure_sparsity

measured = measure_sparsity(model.adapter, config, lambda: model.generate(ids, max_new_tokens=32))
print(measured["model"])
```

`detach()` removes every hook and returns the unchanged base model:

```python
base = model.detach()
print(perplexity(base, windows))
```

## Kernels

The default `auto` backend stores every sparsified weight transposed and times the kernel's launch parameters once
per map shape and device (a few seconds per shape, cached for the process), as `triton_autotune` does; `triton` uses
heuristic launch parameters. Every sparsified call runs the kernel, a call of more than 16 rows in blocks of 16, and
a call under autograd backpropagates through the sparsified map. With independent rows the union of their nonzero
inputs covers most columns, so the kernel rarely beats the dense matmul on several rows. TEAL's default policy keeps
prefill and the exact passes on the unchanged maps for this reason, which sparsifies nothing and claims no saving.

<!-- not run: needs a CUDA GPU -->
```python
model = economize.apply(base, TealConfig(sparsity=0.4), calibration=calibration)   # backend="auto"
out = model.generate(ids, max_new_tokens=128)
```

On an H100 NVL at one row and 50% sparsity, the tuned kernel runs the maps of a Llama-3-8B-shaped model at
1.30-1.71x the speed of the dense cuBLAS matrix-vector product (1.21-1.50x at 40%), and the maps of OLMo-3-7B at
1.38-1.52x. A full decode step of OLMo-3-7B under a CUDA graph at position 256 takes 10.9 ms dense, 9.8 ms with
TEAL at 40% and 9.5 ms at 50% (1.11x and 1.14x). The masked dense reference takes 13.1 ms there. On maps that
are only 896 wide, as in Qwen2.5-0.5B, the kernel is slower than the dense product (0.69x for the query map), so
TEAL saves time only on models of a few billion parameters and more.

## Saving and loading

The calibrated levels and thresholds are buffers of the technique, so a checkpoint loads without calibration data:

```python
model = economize.apply(base, TealConfig(sparsity=0.4, prefill="second_half"), calibration=calibration)
model.save_pretrained("qwen-teal")
model.detach()

model = economize.load(base, "qwen-teal")
print(perplexity(model, windows))
```

## Combining with other techniques

TEAL sparsifies the inputs of the maps and calibrates its thresholds after the weight transforms have run. Its
sparse Triton kernel reads dense floating-point weights, so it combines with transforms that leave the remaining maps
dense, such as removing whole layers (`depth_prune`). Packed low-bit weights (`quant`) and 2:4 sparse weights
(`prune`) are refused, and `economize.incompatibility("teal", "quant")` gives the reason. It also excludes the other
activation-sparsity techniques (`cats`, `dejavu`) and `rotate`, which would change the inputs that the thresholds were
calibrated on.
Here four layers are removed with ShortGPT before TEAL is calibrated:

```python
from economize.techniques.prune import DepthPruneConfig

print(economize.compatible("teal", "depth_prune"), economize.compatible("teal", "quant"))
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, device_map="cuda")
model = economize.apply(base, DepthPruneConfig(method="shortgpt", num_blocks=4),
                        TealConfig(sparsity=0.4, prefill="second_half"), calibration=calibration)
print(perplexity(model, windows))
```

## Configuration

<!-- technique-config: teal -->

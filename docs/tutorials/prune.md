# Weight pruning: magnitude, Wanda and SparseGPT

<!-- technique-info: prune -->

`prune` sets a fraction of the weights of every linear map in the decoder layers to zero, either unstructured (a
fixed fraction of every output row) or in an N:M pattern (at most N nonzeros in every M consecutive input weights).
Three criteria choose the weights. `magnitude` keeps the largest `|W_ij|` and reads no data. Wanda [@sun2024wanda]
scores each weight by `|W_ij| * ||X_j||_2`, the weight's magnitude times the norm of its input channel over the
calibration tokens. SparseGPT [@frantar2023sparsegpt] prunes the columns in blocks of 128 with the Optimal Brain
Surgeon mask and updates the remaining weights of each row through the inverse Hessian `(X^T X)^-1`, so that they
compensate the error of the removed ones. Calibration runs one decoder layer at a time on the outputs of the already
pruned layers. Nothing is trained, and the result is lossy.

The default pattern is 2:4, the one pattern that sparse tensor cores multiply. Its maps are stored as PyTorch
semi-structured sparse tensors, which hold half the values plus a small index and run on the sparse tensor cores of
CUDA GPUs from compute capability 8.0 (A100, A6000, L40, H100) in fp16 or bf16. On other hardware the default raises
a `ConfigError` before any weight changes. Unstructured sparsity and the other N:M patterns have no sparse kernel, so
`PruneConfig` refuses them, together with `semi_structured=False`: either would keep the zeros inside dense tensors,
which costs the full memory and time of the dense model. Pruning rewrites the base weights in place, so the technique
cannot be detached.

## Setup

--8<-- "docs/snippets/setup.md"

--8<-- "docs/snippets/data.md"

Pruning changes the base model, so measure the dense perplexity first. This helper averages the next-token loss over
64 windows of the validation split:

```python
from economize.train import fixed_windows

windows = fixed_windows("val.bin", 64, 1024).cuda()


@torch.no_grad()
def perplexity(model, windows):
    return torch.stack([model(w[None], labels=w[None]).loss for w in windows]).float().mean().exp().item()


dense_ppl = perplexity(base, windows)
```

## Quick start

Wanda with the default 2:4 pattern reads the calibration tensor once:

```python
from economize.techniques.prune import PruneConfig

model = economize.apply(base, PruneConfig(method="wanda"), calibration=calibration)

summary = model.techniques["prune"].summary
print(summary["pattern"], summary["zeros"] / summary["eligible"])   # fraction of zeros in the pruned maps
print(dense_ppl, perplexity(model, windows))
print(tokenizer.decode(model.generate(ids, max_new_tokens=32)[0]))
```

`summary["eligible"]` counts the weights of the selected maps and `summary["zeros"]` the zeros among them. The
embeddings, the norms and the LM head are never pruned. (The page's tests run on a CPU, where no sparse kernel
exists, so they swap in the masked dense reference of the test suite, which computes the same numbers.)

Unstructured sparsity reaches higher fractions of zeros at the same quality, but no kernel turns them into a saving,
so the configuration is refused with that reason:

```python
from economize.errors import ConfigError

try:
    PruneConfig(method="wanda", sparsity=0.5)
except ConfigError as error:
    print(error)   # only 2:4 pruning has a sparse kernel ...
```

## Criteria and patterns

`method` picks the criterion. `targets`, `exclude` and `layers` restrict pruning to some maps and layers (`layers`
is 1-indexed):

```python
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, device_map="cuda")
model = economize.apply(base, PruneConfig(method="sparsegpt", exclude=("self_attn.*",)), calibration=calibration)
print(model.techniques["prune"].summary["pattern"], perplexity(model, windows))
```

SparseGPT also reads `blocksize` (the column block, a multiple of M for N:M) and `percdamp` (the Hessian damping as a
fraction of its mean diagonal). The other criteria reject non-default values of both. `magnitude` needs no
calibration:

```python
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, device_map="cuda")
model = economize.apply(base, PruneConfig(method="magnitude"))
```

Every model must be loaded again before it is pruned again, as above, because pruning changes it in place.

## Sparse kernels

Only the 2:4 pattern stored semi-structured makes the model faster, and it is the default. The sparse GEMM gains
most at large token counts (prefill, verification of long drafts, batched serving) and little at batch-1 decoding.
`semi_structured_kernel` picks the sparse kernel (`"default"`, `"cusparselt"`, `"cutlass"`, or `"auto"`, which times
both sparse kernels on each weight shape and keeps the faster one; every map stays sparse):

<!-- not run: needs a CUDA GPU with sparse tensor cores -->
```python
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, device_map="cuda")
model = economize.apply(base, PruneConfig(method="wanda", semi_structured_kernel="auto"), calibration=calibration)
```

vLLM, SGLang, ONNX Runtime, llama.cpp, MLX and TensorRT-LLM have no 2:4 kernel that economize can hand the weights
to, so their exports refuse a pruned model, and `economize.backend_support("prune")` gives the reason per runtime.

## Saving and loading

A checkpoint stores the configuration. Loading prunes an unmodified base model again with the same calibration data:

```python
model.save_pretrained("qwen-wanda")

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, device_map="cuda")
model = economize.load(base, "qwen-wanda", calibration=calibration)
```

## Combining with other techniques

Semi-structured sparse tensors cannot be quantized or factorized, and no installed kernel multiplies a weight that is
both 2:4 sparse and quantized, so `prune` is refused together with `quant` or `lowrank`:

```python
from economize.techniques.quant import QuantConfig

print(economize.compatible(PruneConfig(), QuantConfig()))   # False
print(economize.incompatibility("prune", "quant"))
```

## Configuration

<!-- technique-config: prune -->

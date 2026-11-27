# Compacted KV-cache eviction

<!-- technique-info: kv_evict_fused -->

`kv_evict_fused` runs the prompt-time eviction policies of [`kv_evict`](kv_evict.md), SnapKV [@li2024snapkv],
PyramidKV [@cai2024pyramidkv] and the prompt-time form of H2O [@zhang2023h2o], and changes how attention reads the
result. These three policies select once, right after the prompt pass, and never change the selection. Every covered
layer stores its K/V in a pool per row and KV head that holds only the kept prompt entries and the generated ones,
and the pool is reallocated to that size at the end of the prompt pass, so the evicted entries free their memory.
economize's attention kernel attends over the pool under a per-head mask, and a decoding step reads
`kept + generated` entries per head instead of the whole cache.

The selection, the keep mask, the storage and the byte accounting are those of `kv_evict` with the same fields, so
the greedy tokens equal those of `kv_evict` up to the summation order of the softmax. The pools decode eagerly,
without CUDA graphs. Prefer the technique on a CUDA GPU with long prompts and a prompt-time policy, and `kv_evict`
for StreamingLLM, the decoding-time form of H2O and other attention implementations.

## Setup

Every tutorial starts from the same model and prompt:

--8<-- "docs/snippets/setup.md"

--8<-- "docs/snippets/data.md"

## Quick start

The compact cache is read by economize's attention kernel. `economize.attention.install()` registers it with
`transformers`, and the model selects it by name, at load time with `attn_implementation="economize"` or afterwards:

```python
import economize.attention

economize.attention.install()
base.set_attn_implementation("economize")
```

A long prompt and the plain model's greedy output on it as the reference:

<!-- test-substitute: texts\[:20\] => texts[:3] -->
```python
text = "\n\n".join(texts[:20]) + "\n\n" + tokenizer.decode(ids[0]) + "\n"
prompt = tokenizer(text, return_tensors="pt").input_ids.cuda()

plain = economize.apply(base)
reference = plain.decode(prompt[0], 64).tokens
plain.detach()
```

`FusedKVEvictConfig` takes the fields of `KVEvictConfig`, with SnapKV as the default method:

<!-- test-substitute: heavy=480 => heavy=96 -->
```python
from economize.techniques.kv_evict_fused import FusedKVEvictConfig

model = economize.apply(base, FusedKVEvictConfig(method="snapkv", heavy=480, observation_window=32))
economize.attention.kernel_usage(reset=True)
result = model.decode(prompt[0], 64)

stats = model.techniques["kv_evict_fused"].cost_summary(result)
print(stats["kv_bytes"], stats["kv_bytes_full"], stats["kv_compression"])
print((result.tokens == reference).float().mean().item())   # agreement with the plain model
print(economize.attention.usage_summary())                  # which attention path each call took
model.detach()
```

On a GPU the decoding steps run on the kernel path over the pools. On a CPU the kernel falls back to `sdpa` over the
same pools, so the tokens and the byte counts equal those of `kv_evict`.

Methods that keep evicting while decoding are refused when the configuration is built, and the technique checks the
attention implementation when it is applied:

```python
try:
    FusedKVEvictConfig(method="streaming")
except economize.ConfigError as error:
    print(error)

base.set_attn_implementation("sdpa")
try:
    economize.apply(base, FusedKVEvictConfig())
except economize.IncompatibleTechniquesError as error:
    print(error)
base.set_attn_implementation("economize")
```

## Combining with other techniques

`kv_evict_fused` is the model's eviction technique, so it refuses `kv_evict` and DuoAttention. The pools take the
covered layers out of the inner cache. Over `kv_fp8` they hold its fp8 codes (fp8 bytes plus, under `scale="token"`,
each entry's fp32 scale), and the kernel receives the decoded keys and values of the pools, so the pools take the fp8
size. KIVI quantizes keys per channel over groups of tokens, which a pool of single entries cannot hold, and
`kivi_fused` and `kv_fp8_fused` hand their own buffers to their kernels, so these three are refused. Quest reads its
pages by position in the full cache and is refused too, as are the trainable layer copies of `dmtd` and of `jump`
and `early_exit` with `adaptation="full"`, which write the cache past the layers the pools hook. MInference changes
only the prefill and composes:

```python
from economize.core.compatibility import incompatibility
from economize.techniques.kv_quant import FP8KVConfig, KIVIConfig
from economize.techniques.minference import MInferenceConfig

print(incompatibility(FusedKVEvictConfig(), KIVIConfig()))
print(economize.compatible(FusedKVEvictConfig(), FP8KVConfig(scale="token")))   # True
print(economize.compatible(FusedKVEvictConfig(), MInferenceConfig()))           # True
```

## Serving

The policies keep a different set of entries per KV head, which the paged caches of vLLM, SGLang and TensorRT-LLM
cannot hold, so the technique runs in `transformers` only:

```python
print(economize.backend_support("kv_evict_fused")["vllm"].detail)
```

## Configuration

<!-- technique-config: kv_evict_fused -->

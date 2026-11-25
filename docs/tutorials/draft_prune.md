# Drafter-only pruning

<!-- technique-info: draft_prune -->

Drafter-only pruning sets `n` of every `m` consecutive input weights of each output row of a drafter to zero, by
default two of every four, and leaves the base model dense. It is the pruning counterpart of
[draft-only quantization](draft_quant.md). The drafter is a separate technique, such as an EAGLE-3 head, and
`draft_prune` prunes the linear maps that this drafter adds: the drafter's `draft_modules()` when it defines them,
otherwise every `nn.Linear` in its module tree. Maps whose weight is a base-model parameter and LoRA factors are left
alone, and so is a map whose input width is not a multiple of `m`. The weights with the smallest magnitude in each
group are removed, which reads no data, so the score is `magnitude`. Since the dense base model verifies every drafted
token, the output does not change and the technique is lossless. What changes is the cost of a draft step and
possibly the acceptance rate. Nothing is trained.

## Setup

Every tutorial starts from the same model and prompt:

--8<-- "docs/snippets/setup.md"

--8<-- "docs/snippets/data.md"

## Quick start

`draft_prune` needs exactly one drafter with modules of its own in the same recipe, and it attaches after it. On a
CPU the masked dense weights are kept (`semi_structured=False`):

```python
from economize.techniques.draft_prune import DraftPruneConfig
from economize.techniques.eagle3 import Eagle3Config

model = economize.apply(base, Eagle3Config(), DraftPruneConfig(semi_structured=False),
                        decoding=economize.DecodeConfig(cycle_length=6))
print(model.techniques["draft_prune"].summary)  # pruned modules, pattern, sparsity and storage

result = model.decode(ids[0], 64)
print(tokenizer.decode(result.tokens))
print(result.mean_accepted)            # accepted drafts per verification
model.detach()
```

The output is the model's greedy output token for token. `detach()` restores the drafter's original weights bit for
bit. A drafter without modules of its own, such as prompt lookup, REST or a separate draft model, is refused:

```python
from economize.techniques.lookup import LookupConfig

print(economize.compatible(DraftPruneConfig(), Eagle3Config()))   # True
print(economize.compatible(DraftPruneConfig(), LookupConfig()))   # False
```

A drafter is trained dense and pruned afterwards, in the same way as [draft-only quantization](draft_quant.md):
append `DraftPruneConfig` to the configurations of a saved checkpoint and attach it again. Comparing `mean_accepted`
of the dense and the pruned head on prompts of the target workload shows what the pruning costs.

## Sparse kernels

The default `semi_structured=True` stores each 2:4-pruned map as a PyTorch semi-structured sparse tensor, which needs
a CUDA GPU of compute capability 8.0 or newer and half-precision weights. `semi_structured_kernel` picks the kernel
(`"default"`, `"cusparselt"`, `"cutlass"`, `"dense"`, or `"auto"`, which times each weight shape and keeps a map dense
when the sparse kernel is not faster). A draft step at batch 1 reads every weight once and is bound by memory
traffic, so the sparse kernels gain little on the narrow maps of a small drafter. The wide up and gate projections of
an MLP gain the most.

<!-- not run: needs a CUDA GPU with sparse tensor cores -->
```python
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, device_map="cuda")
model = economize.apply(base, Eagle3Config(), DraftPruneConfig(semi_structured_kernel="auto"),
                        decoding=economize.DecodeConfig(cycle_length=6))
```

Other patterns, such as `n=1, m=4`, are kept as masked dense weights and only show the effect on the acceptance rate.

## Serving

vLLM and SGLang load hidden-state drafters only with dense float weights, so their exports refuse a drafter stored
semi-structured. With `semi_structured=False` they receive the masked dense weights: the engine then reproduces the
acceptance of the pruned head without its saving, which `economize.backend_support` reports as simulated.

## Configuration

<!-- technique-config: draft_prune -->

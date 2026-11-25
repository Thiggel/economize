# Hierarchical drafting

<!-- technique-info: draft_model_hier -->

`draft_model_hier` is [two-model speculative decoding](draft_model.md) with a draft LM that is itself accelerated by
economize techniques. The base model verifies as usual, so greedy decoding returns the base model's own tokens and
the `rejection` verifier keeps its distribution. What changes is how the draft LM produces a cycle's drafts. A
technique that only changes its weights, such as int4 quantization, makes every draft step cheaper. A drafting
technique on the draft LM, such as an EAGLE-3 head or a trained early exit, gives it a drafter of its own, which
speeds up the draft LM in the same way a self-drafter speeds up a base model.

With an inner drafter, every cycle starts with an exact catch-up of the draft LM over the committed tokens it has not
run through all its layers. This pass gives the first draft, the token the plain draft LM would propose, and the exact
hidden states that the inner drafter conditions on. The inner drafter's cheap steps then give the remaining drafts of
the cycle. A rejected draft leaves nothing behind, since the next catch-up recomputes every position after the last
exact one. The inner techniques are attached to the draft LM with `economize.apply` (given as configurations) or
`economize.load` (given as the directory of an economize checkpoint trained on the draft LM).

## Setup

Every tutorial starts from the same model and prompt:

--8<-- "docs/snippets/setup.md"

## Quick start

The page drafts for Qwen2.5-7B-Instruct with Qwen2.5-0.5B-Instruct and quantizes the draft LM's weights to int4.
Nothing is trained:

```python
from economize.techniques.draft_model_hier import HierDraftModelConfig
from economize.techniques.quant import QuantConfig

big = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda")
model = economize.apply(
    big,
    HierDraftModelConfig(model="Qwen/Qwen2.5-0.5B-Instruct", dtype="bfloat16",
                         inner=(QuantConfig(format="int4", method="rtn", group_size=128),)),
    decoding=economize.DecodeConfig(cycle_length=5),
)

result = model.decode(ids[0], 64)
print(tokenizer.decode(result.tokens))
print(result.mean_accepted)            # accepted drafts per verification
```

The quantized draft LM drafts exactly like a plain draft LM, so this row differs from `draft_model` only in the cost
of a draft step and in the drafts the quantized weights produce.

## A trained drafter inside the draft LM

A drafter for the draft LM is trained on the draft LM alone, as in the [EAGLE-3 tutorial](eagle3.md), and saved as
an economize checkpoint. `inner` then names that directory:

<!-- not run: trains an EAGLE-3 head for 2000 steps -->
```python
from economize.techniques.eagle3 import Eagle3Config
from economize.train import fit

draft = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.bfloat16, device_map="cuda")
fit(economize.apply(draft, Eagle3Config()), "train.bin", steps=2000, batch_size=8, seq_len=1024,
    output_dir="runs/draft_eagle3")

model.detach()
model = economize.apply(
    big,
    HierDraftModelConfig(model="Qwen/Qwen2.5-0.5B-Instruct", dtype="bfloat16", inner="runs/draft_eagle3/final"),
    decoding=economize.DecodeConfig(cycle_length=5),
)
```

The inner technique can also be given as a configuration, e.g. `inner=(EarlyExitConfig(exit_layer=16,
adaptation="full"),)`, in which case its trainable parts start from their initialization. In a configuration string
(the `tech:` lines of the benchmark scripts) `inner` is either a checkpoint path or a list of techniques written as
`name:key=value;key=value|name2:...`, with JSON values.

The call log keeps the inner drafter's events and moves them to the draft LM's networks: calls of the draft LM's own
layers are logged under the module `draft_model`, and calls of a separate network of the inner technique under
`draft_model.<module>`, such as `draft_model.eagle3`. A cost model prices the latter with an entry of that name.

## Saving and loading

The checkpoint holds the configuration, and loading reads the draft LM again from `model` and attaches the inner
techniques again (from their own checkpoint when `inner` names one):

```python
model.save_pretrained("hier_draft")
model.detach()

model = economize.load(big, "hier_draft", decoding=economize.DecodeConfig(cycle_length=5))
```

## Serving

vLLM and SGLang run a draft model as one plain forward per draft token, so they refuse this technique. A quantized
draft LM alone is served as [`draft_model`](draft_model.md#serving) from its quantized checkpoint.

## Configuration

<!-- technique-config: draft_model_hier -->

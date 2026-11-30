# Changelog

## 0.8.0 (2026-11-30)

### Added

- vLLM serves `eagle` (EAGLE-1/2) heads: the `"vllm/eagle"` exporter writes a one-layer Llama draft folder for
  `method="eagle"`. A head without `fc` bias runs on vLLM's `EagleLlamaForCausalLM`, a head with one on
  `EagleEconomizeLlamaForCausalLM`, which economize's vLLM plugin registers. Greedy decoding matches plain vLLM in
  the GPU tests (`test_lossless_drafter[eagle]`, `[eagle_nobias]`). EAGLE-2's dynamic tree is served as a chain.
- The `"sglang/eagle"` exporter writes the same head as SGLang's `LlamaForCausalLMEagle` folder (a zero `fc.bias`
  when the head has none) for `speculative_algorithm="EAGLE"`. economize has not run it on SGLang, so
  `backend_support` reports it as `untested`.
- `SglangTechnique.verified`: an SGLang adapter written from SGLang's sources but never run there reports
  `untested` instead of `real`.
- KV eviction combines with `kv_fp8` on the transformers runtime with real storage: `kv_evict` (streaming and the
  score-based methods), `kv_evict_fused` and `duo_attention` wrap the fp8 cache and keep fp8 codes in their own
  rings and pools (the fp8 bytes plus, under `scale="token"`, the entry's fp32 scale), decoded on every read as
  `kv_fp8` decodes its bytes. The codec is an extension point: `EntryCodec`, `IdentityCodec` and `codec_of` in
  `techniques/_kv/codec.py`, `CacheWrapper.entry_codec()`, and `KVCacheTechnique.encodes_entries(config)`, which
  says whether a KV technique can be stored entry by entry under eviction. `kv_bytes` counts the kept entries at the
  fp8 size. The pair decodes eagerly. KIVI, `kivi_fused` and `kv_fp8_fused` still refuse eviction: KIVI quantizes
  keys per channel over groups of tokens, so no entry has a code of its own, and `kv_fp8_fused` hands its kernel the
  fp8 pages it owns.

### Changed

- Score-based eviction on transformers (`kv_evict` with h2o, snapkv, pyramidkv or h2o_prefill) stores only the kept
  entries: `CompactEvictionCache` holds per-KV-head pools that are compacted when a pass does not fit and shrunk to
  the kept size plus headroom (`headroom`, default 256) once at most half of a pool is used. Streaming keeps its
  sink-and-ring `CompactWindowCache`. The scored pools are eager (no CUDA graphs).
- `kv_evict_fused` frees the evicted prompt entries: its `FusedEvictionCache` is the compact pool cache, and the
  dense cache beside the compact buffers is gone. It decodes eagerly, so it lost its CUDA graphs.
- `duo_attention` stores its streaming heads per head with the sink and recent window only (`DuoAttentionCache`);
  retrieval heads keep the full cache. Layers that mix both kinds attend over a transient dense copy of the layer.
- `kivi_fused` keeps only the packed codes, like `kivi`, and no dense buffer.
- Eviction and the KV quantizers that cannot be stored entry by entry (`kivi`, `kivi_fused`, `kv_fp8_fused`) refuse
  each other; `kv_fp8` combines with eviction (see Added). Eviction
  is refused with Quest, with magicdec and triforce, on the draft path of `DraftWith`, with attention other than
  sdpa, eager or economize, and with techniques that copy layers; KIVI refuses eviction, Quest and layer copies.
- New hook `Technique.copies_layers_for(config)`: True when a technique runs trainable copies of decoder layers
  (jump, dmtd and early_exit with `adaptation="full"`), which the cache-owning KV techniques refuse.
- vLLM `kivi` and `kivi_fused` store KIVI's cache for real. vLLM's pages now hold only the packed cell of each
  token and KV head (codes, value scales and zero points, and a share of the key group's per-channel scales and zero
  points), so vLLM sizes its KV cache from it and fits about `16 / bits` times the tokens of a 16-bit cache (4x a
  float32 cache at 4 bits, checked against `num_gpu_blocks` on Qwen2.5-0.5B). The full-precision residual lives in a
  per-request ring outside the pages, and both techniques attend with one paged kernel that dequantizes the codes in
  registers. Previously every cell kept the dense K/V beside the codes and `kivi` attended over fake-quantized dense
  entries, which saved no memory.
- vLLM KIVI refuses, with the reason, what this storage cannot serve: `layers=(...)` subsets, drafters with attention
  layers or proposers of their own (EAGLE-3, Medusa, draft models, n-gram lookup; EAGLE-3 was served before),
  sliding-window layers and head sizes that are not a power of two of at least 16. Self-drafters (early exit, layer
  skip, FREE) are served; a verification pass moves the frontiers once per pass, so their tokens can differ from
  plain KIVI decoding at near ties. Chunked prefill is now off with KIVI, and the page size is `lcm(16, group_size)`.
- The compressed-tensors quantization backend is export-only (`to_compressed_tensors`, vLLM and SGLang
  checkpoints). Its PyTorch forward is refused, since no PyTorch kernel reads its codes; only the calibration passes
  of techniques stacked on it in `economize.apply` (FP8 KV scales, TEAL thresholds) run its dequantized weights.
- `prune` (2:4) is incompatible with `quant` and `lowrank`, which cannot rewrite semi-structured sparse tensors.
- ONNX, MLX, GGUF and TensorRT-LLM exports refuse 2:4 pruning and weights without packed codes, with the reason.
- vLLM and SGLang serving refuse 2:4 pruning (vLLM 0.30 has no sparse checkpoint format and no 2:4 GEMM) and
  `draft_quant` (its drafter would run at the dense cost). SGLang refuses `quant`.
- vLLM serves `lowrank` only as factored layers and never multiplies the factors out. It refuses `lowrank` next to
  a compressed-tensors base or a LoRA drafter, on MoE experts, and with quantized factors.
- `economize.backend_support` reports vLLM's `nvfp4` / `mxfp4` as real: they keep packed FP4 weights and run on
  the FP4 tensor-core GEMMs from Blackwell (sm100) on and on Marlin W4A16 before.
- TEAL (`TEAL_BACKENDS`) and CATS / Deja Vu (`MLP_SPARSITY_BACKENDS`) no longer register a `"dense"` backend, which
  multiplied masked activations with the dense weights and gave the technique's quality without its saving. The
  remaining backends (`auto`, `triton`, and for TEAL `triton_autotune`) run the sparse kernels on every sparsified
  call, calls of more than 16 rows in blocks of 16, and backpropagate through them under autograd. They raise
  `ConfigError` when the technique is applied, before any calibration batch is read, naming every map the kernels
  cannot serve (no Triton or CUDA device, a CPU, float32, quantized or packed weight). The masked references live in
  the tests (`tests/reference_backends.py`) and TEAL's calibration search keeps its own private masking hooks.
- MagicDec and TriForce no longer offer `view="masked"`; the gathered view is the only built-in view. A draft layer
  whose view would cover its whole cache (a short context, or a TriForce selection with an invalid row) reads the
  whole cache with the entries outside the view masked, so its draft does not depend on the cache's width, and
  claims no saving. TriForce refuses multi-head latent attention caches (DeepSeek-V2/V3), where each
  KV head cannot read its own chunks, with a `ConfigError` at apply time; MagicDec serves them.
- `DraftWith` refuses, with `ConfigError` at attach time, to hold a technique whose configuration only simulates its
  saving, and `backend_support` gives the same reason. The unsupported reasons of a held technique are passed on as
  `"<technique> (on the draft path): <reason>"`, so a `DraftWith` path never reports `SIMULATED`.
  `economize.incompatibility` now also reports a technique that a `DraftWith` holds and the recipe applies to the
  model as well ("list it once"), which before surfaced only when the recipe was applied.
- The refusals of the SGLang drafters medusa, hydra, kangaroo, rest and suffix_decoding, of teal and lowrank on
  SGLang, of draft_model_hier on vLLM and of eagle3 on TensorRT-LLM name the missing engine feature precisely
  (SGLang's plugin registry takes a whole V2 worker; it has no registry for a custom linear method; vLLM runs a
  draft model as one plain forward; TensorRT-LLM runs EAGLE-3 only in its PyTorch backend from Hugging Face folders).

### Removed

- `KVEvictConfig(storage="masked")`: eviction always frees the evicted entries (`storage="compact"` is the only
  registered storage). A policy that cannot be compacted is refused with a reason.
- `KIVIConfig(storage="simulated")` and the dense simulation in `kv_quant/kivi.py`: `"packed"` is the only storage.
  The numerical reference of the removed paths lives in `tests/kv_reference.py`, and the tests compare the real
  caches against it.
- The `"fake"` quantization backend. It kept dequantized weights in the model dtype, which reproduced a format's
  numerics without its memory or speed saving. `backend="auto"` picks a real kernel or raises an error naming what to
  install. The test suite has its own dequantized reference (`tests/references.py`).
- Masked dense pruning: `PruneConfig` and `DraftPruneConfig` accept only the 2:4 pattern stored as semi-structured
  sparse tensors. Unstructured fractions, other N:M patterns, `semi_structured=False` and the `"dense"` kernel are
  refused when the config is built. `kernel="auto"` times cuSPARSELt against CUTLASS and keeps the faster one.
- `ExportBuilder.densify()`. No exporter or serving layer writes dequantized, masked or multiplied-out weights in
  place of the compressed ones.
- The `DENSIFIED` support level of the vLLM and SGLang adapters (a technique served with its weights multiplied
  out, reported as simulated). No adapter used it: a serving engine runs a technique in its own format or refuses it.

## 0.7.1 (2026-11-25)

### Fixed

- `EfficientModel.generate` accepts the empty cache that transformers 5.24 hands over under the renamed kwarg
  `cache` (formerly `past_key_values`), instead of raising `ConfigError: economize generate cannot forward the model
  inputs ['cache']`. A prefilled cache is rejected under either name.
- transformers is capped below 5.24 (`transformers>=5.0,<5.24`) until the rest of economize is ported to the
  renamed cache kwarg.

## 0.7.0 (2026-11-25)

### Added

- Dynamic-depth techniques as self-speculative drafters: `DraftWith(<dynamic-depth config>)` holds GateSkip, CALM,
  SkipDecode, LoRA-Drop, FlexiDepth or MoD on the draft path only. The drafter runs single-row draft steps through
  the new step engine `economize.decoding.DepthSteps`, and the verify pass refills the K/V of the skipped layers, so
  greedy decoding stays exact (fp32 tests show token equality for the GateSkip, CALM, SkipDecode and LoRA-Drop
  drafters).
- `DepthSteps` runs one-token decode steps of a single row without the skipped layers: `LayerPolicy` gained a step
  interface (planned / probe / after_probe / step_op / after_op / end_step), the host plans each layer, skipped
  layers launch no kernels, and the segments between router probes or exit signals replay from CUDA graphs. GateSkip,
  MoD, FlexiDepth, SkipDecode, CALM (state, softmax and classifier confidence) and LoRA-Drop implement it; batches
  and policies without it keep the eager path.
- `CalmConfig(exit_stride=...)` measures the exit confidence every `exit_stride` layers from `min_layer`, and
  GateSkip, FlexiDepth and MoD take `decision_group` (layers decided together at inference; 0 decides once per
  token), so a decode step needs one host sync per group instead of one per probe.
- Techniques can be stacked on a trained checkpoint: `attach()` accepts techniques the checkpoint holds no state for
  and builds and calibrates them at attach (CATS, TEAL, Deja Vu, FLAP, ...). After a weight transform, techniques with
  a loaded state take over the dense copies of base layers made by their first build
  (`economize.modules.reusing_copies`), so a full-copy drafter survives int4 or 2:4 kernels and low-rank
  factorization. `Technique.rebuild_config` and `Technique.rebuild_state` let a technique adapt its config and state
  to the rewritten model (for example renumber layer indices after depth pruning).
- `docs/data/method_status.yaml` records, for every implemented method, its paper, the result economize measured
  against the paper's number, the reproduction studies and a verdict. The homepage and the README show it as one table
  per family (`python docs/hooks/method_status.py --write-readme` refreshes the README copy; a test fails when it is
  stale).

### Fixed

- EAGLE-3 and Kangaroo draft layers pin the q/k/v biases they resolved against the original model across weight
  rewrites, so a compensating width prune (FLAP) that switches on the base model's attention biases no longer breaks
  their rebuild.
- A draft head width pinned in the config is validated against the full-attention layer's width (on Gemma-4 the
  full-attention heads are wider than the sliding ones), instead of being rejected.
- `DepthMeter` moves per-layer counts to its table's device, so dynamic-depth policies work on a model split over
  several GPUs (`device_map="auto"`).
- `OffloadedAdamW` synchronizes every device before the CPU update and before evaluation, and the trainer skips the
  pre-evaluation `torch.cuda.empty_cache()` under expandable segments, which crashed multi-GPU runs.

## 0.6.0 (2026-11-21)

### Changed

- The core dependencies are capped below their next major release (`torch<3`, `transformers<6`, `safetensors<1`,
  `huggingface_hub<3`), since economize relies on transformers' cache and modeling classes and on torch custom ops
  that a major release may change.
- The sdist and wheel ship a `NOTICE` file that names the third-party code and data the distribution contains (the
  Medusa tree, vLLM's Marlin packing, and the MInference, SmoothQuant and KVCache-Factory transcriptions that the
  tests use as references) with their licenses and copyright notices.
- The TriForce chunk-selection test compares with a reference written from the paper (Sun et al., 2024, Section 4.1)
  instead of a transcription of the official code, whose repository publishes no license.
- Checkpoints record a `schema_version` in `economize_config.json`. Loading upgrades older checkpoints through the
  registered steps of `economize.core.serialization.MIGRATIONS` (checkpoints without a version, including effkit
  ones, are version 0) and refuses a newer schema with the release to install.
- Configuration fields unknown to this release (saved by a newer one) are dropped with an `UnknownFieldWarning`
  instead of failing the load, and fields an older release did not save take their defaults.
- Releases are published by `.github/workflows/release.yml` only after the full CI passes on the tagged commit,
  and CI tests Python 3.10 to 3.13.
- Training state and result files are read with `torch.load(weights_only=True)`: a file holding code objects raises
  `CheckpointFormatError` instead of running it. Register trusted custom types with
  `torch.serialization.add_safe_globals`. Older state files still load.
- Per-rank, per-epoch and per-position seeds are derived with `economize.train.utils.spawn_seed` (numpy `SeedSequence`)
  instead of `seed + rank` and `seed + epoch`, so neighbouring seeds no longer share streams. Random sources draw
  different (equally distributed) batches than in 0.5.0 for the same seed.
- A `LoaderSource` (what `fit` and `as_source` make of a `DataLoader`) reseeds the loader's shuffling generator from the seed and
  epoch, so resuming through a shuffling `DataLoader` reproduces the batches of an uninterrupted run.
- `fit` raises `NonFiniteLossError` when a loss is NaN or infinite, before the optimizer step is applied (it used
  to apply the step and corrupt the weights). `TrainConfig(nonfinite="skip")` drops such steps with a warning,
  `"warn"` keeps the old behaviour.
- `TrainConfig(autocast="float16")` scales the loss with `torch.amp.GradScaler`; the scale is logged as `loss_scale`
  and checkpointed.
- `fit` draws past batches in which no next-token prediction counts (logged as `skipped_batches`), and `evaluate`
  leaves them out instead of averaging a 0/0. A source that only yields such batches raises `ConfigError`.
- The base model's own `generate` raises `ConfigError` while a lossy technique that acts only in economize's decoding
  loop is attached (a KV-cache technique or dynamic depth): it used to decode the unmodified model without any error.
  Call `generate` on the `EfficientModel`, or `detach()` it first.
- `EffTrainer` handles a NaN or infinite loss like `fit`: it raises `NonFiniteLossError` before the optimizer applies
  the step (`transformers` applied it and only hid the NaN from the logs), and `nonfinite="skip"` or `"warn"`
  (an `EffTrainer` argument or an `EffTrainingArguments` field) drops the step's gradients or applies it with a
  warning. A micro-batch in which no prediction counts is logged as `skipped_batches` with a warning, an optimizer
  step made only of such batches leaves the parameters unchanged, and 1000 of them in a row raise `ConfigError`.
- `larger_teacher` keeps the teacher in evaluation mode, so dropout in the larger model no longer perturbs the
  distillation targets.
- `economize_training_args` sets the objective's schedule with its `min_lr_ratio` floor as `economize_schedule`,
  so `EffTrainer` follows the learning rates of `fit` (it used to pick the `transformers` cosine, which decays to
  zero). Pass `lr_scheduler_type=` for a `transformers` schedule.
- The vLLM plugin, the SGLang draft model and `sync_drafter` check the installed vLLM, SGLang and TRL release against
  `economize._compat.ENGINES` before touching private engine classes. `VllmPlan.llm`, `SglangPlan.engine` and
  `sync_drafter` raise `UnsupportedEngineVersionError` outside the supported range; the engine plugins log an error
  and install nothing (they used to warn and patch anyway). `ECONOMIZE_ALLOW_UNTESTED_ENGINES=vllm,sglang,trl` turns
  this into an `UntestedEngineWarning`. The `sglang` extra is capped at `<0.6`.
- `economize.from_pretrained` loads the base model at the revision the checkpoint records (only the Hub loader did),
  through `economize.core.serialization.resolve_base_model`, which the Hub and lm-eval loaders share.
  `trust_remote_code=True` is refused with a `ConfigError` when only the checkpoint names the base repository: name
  the base model explicitly to run its code.
- `generate` with `do_sample=True` (the default of `pipeline("text-generation")`) on a drafting model whose
  verifier is not named verifies by rejection sampling, which keeps the sampled distribution exact. It used to raise
  `ConfigError` for the implicit greedy verifier. A verifier named explicitly is kept, and a greedy one still raises.
- `model.half()`, `model.double()` and `model.to(dtype)` on an `EfficientModel` with an `early_exit` drafter
  cast the base model and leave the drafter's float32 parameters in float32
  (`economize.modules.Float32Parameters`). The drafter used to be cast too and then failed on its float32 inputs.

## 0.5.0 (2026-11-18)

### Added

- Draft views: `draft_with` (`DraftWith(TealConfig(), QuantConfig(), ...)`) runs any technique that declares
  `draft_copies` on the draft path of a self-speculative drafter and verifies with the unmodified model, so a
  lossy technique decodes losslessly. `teal`, `kv_evict` (shared layer copies), `quant`, `prune`, `lowrank`
  (owned copies) and `depth_prune` (skipped on draft steps, equal to `layer_skip` for the same set) opt in.
  New hooks on `Technique`: `draft_copies`, `attach_draft`, `detach_draft`, `draft_policy`, `draft_skips`,
  `wraps_cache`; `ArchAdapter.with_layers` and `CacheWrapper(draft_only=True)` back them. A held `kv_evict`
  keeps its entries in masked storage, since the verifying model reads every entry.
- `mod` takes an inference `threshold` on the router logit (a token runs a routed layer when its logit exceeds it).
  The default `0` is the paper's rule and the previous behaviour.
- `economize.train` exports the `LogitDistill` objective.
- Model zoo: EAGLE-3 draft heads for Llama-3.1-8B-Instruct and the mixture-of-experts models Qwen3.5-35B-A3B and
  gemma-4-26B-A4B-it, and speedup figures at every measured decoding setting ([docs/model_zoo.md](docs/model_zoo.md)).
- The `all` extra also installs the export runtimes `gguf`, `onnx` and `mlx` (macOS only). It still leaves out the
  serving engines, which pin their own torch build, and `llama-cpp`, which compiles from source.
- Unsloth `FastLanguageModel` bases: economize applies to them once their modules run the transformers forward
  (documented in [docs/ecosystem.md](docs/ecosystem.md), GPU test skipped without `unsloth`).
- Documentation: a page for choosing a technique by situation ([docs/choosing.md](docs/choosing.md)) and a
  reproductions page whose tables are generated from the validated data file `docs/data/reproductions.yaml`.
- Reproductions: KV-cache eviction (SnapKV, H2O, StreamingLLM at budgets 128 and 2048) on Llama-3-8B-Instruct
  against PyramidKV's LongBench table. H2O at budget 128 matches the paper (35.37) with `method="h2o_prefill"`.
- Reproductions: 21 further studies from measured runs, covering AWQ, GPTQ and QServe-style weight quantization,
  torchao FP8, magnitude, SparseGPT and Wanda pruning, SLEB block removal, SVD-LLM, KIVI, FP8 KV caches, prompt
  lookup decoding and an EAGLE-3 speculator in the speculators format.
- Quantization backend `triton`: a weight-only int8 / fp8 GEMM in Triton that decodes the 8-bit codes in registers
  (sm80+, bf16 or fp16, no vLLM needed). `auto` picks it before `torchao`, whose weight-only int8 and weight-only fp8
  dequantize the whole weight on every eager call.

### Changed

- Weight compression runs on a real kernel by default or is refused with the reason (breaking). `quant` and
  `draft_quant` default to `backend="auto"`, the best installed kernel (`machete`, `marlin`, `cutlass`, then
  `torchao`; registry `AUTO_QUANT_CANDIDATES`, entry-point group `economize.auto_quant`), and the summary key `kernel`
  names the choice; `backend="fake"` is the dequantized reference. `prune` stores its default 2:4 weights as
  `SparseSemiStructuredTensor` (`semi_structured=None`; needs a CUDA sm80+ GPU and fp16 / bf16 weights) and refuses
  other patterns unless `semi_structured=False` asks for the masked dense reference. `economize.backend_support`
  reports the reference paths as simulated.
- Techniques declare which weight layouts they store (`WeightStorage`) and read (`WeightAccess`), and
  `Technique.conflict` compares them. The default `prune` therefore no longer combines with `quant` or `lowrank`, and
  `teal`, `cats` and `dejavu` with their Triton kernels refuse `quant` with a real kernel and `prune` with 2:4
  storage. Dense-weight references (`quant(backend="fake")`, compressed-tensors, `prune(semi_structured=False)`)
  still combine.
- vLLM and SGLang refuse `prune`, `littlebit` and `draft_quant` with a kernel backend (SGLang also `lowrank`). GGUF,
  MLX, ONNX and TensorRT-LLM exports raise `UnsupportedBackendError` for layouts their format cannot store instead
  of writing them dense. ONNX exports keep `lowrank` factored (two `MatMul` nodes per map).
- `teal`, `cats` and `dejavu` default to `backend="auto"`: Triton kernels with launch parameters tuned per map shape
  on the device, and a dense fallback for multi-row calls where the tuned kernel loses (`KernelPlan`). Without CUDA,
  Triton or 16-bit weights they raise `ConfigError`; `backend="dense"` is the masked reference and reports SIMULATED.
- `magicdec` and `triforce` default to `view="gathered"`: each draft layer attends over a gathered copy of its
  budget's KV entries, so draft attention FLOPs and KV reads scale with the budget on every attention
  implementation. `view="masked"` is the reference; TriForce falls back to it on multi-head latent attention caches.
  The GGUF and MLX backends refuse both drafters.
- Documentation: citations in APA style from one bibliography, per-family technique tables, a backend support
  matrix, and README / tutorial combination examples restricted to stacks that save for real and pass
  `economize.compatible` (checked by `tests/docs/test_doc_combinations.py`).
- `kv_evict` with `method="streaming"` frees the evicted entries: the default `storage="compact"` keeps the sinks
  and a ring of `recent + headroom` entries per covered layer (`CompactWindowCache`), under spec decoding, trees,
  batching, chunked prefill and CUDA graphs, with the tokens of the masked storage. `storage="masked"` is the
  simulated reference, which the score-based methods keep; compact storage falls back to it next to another KV
  technique, under other attention implementations and for shared or copied KV layers. A chunked prompt must fit
  into `recent + headroom` entries and a verify pass into `headroom`, or a `ConfigError` names the headroom.
- StreamingLLM trims the cache to the window at the end of the prompt pass, so draft steps after the prompt see
  only the sinks and the window, as in the reference (outputs at `cycle_length=1` are unchanged).
- `kivi` stores its covered layers packed by default (`KIVIConfig(storage="packed")`): `bits`-bit codes, fp16
  scales and zero points (keys per channel, values per token) and a full-precision ring of `residual_length +
  headroom` recent entries. The inner cache allocates no dense buffer for these layers, so the cache holds about
  `bits / 16 + 2 / group_size` of the bf16 bytes (`PackedKIVICache.allocated_bytes`), and the decoded tokens equal
  those of the simulated storage. Attention kernels that read the `"kivi"` packed format get the codes, others a
  transient dense copy per layer. `backend_support("kivi")` reports the Transformers path as real.
  `storage="simulated"` keeps the previous in-place reference with dense buffers; the default falls back to it next
  to another KV technique on the same cache and under `kivi_fused`. Storages are a registry (`KIVI_STORAGES`,
  entry-point group `economize.kivi_storages`). The packed storage decodes eagerly (no CUDA graphs) and refuses a
  cycle that writes past its ring (raise `headroom`) and scales beyond the fp16 range.
- `import economize` no longer imports `transformers.cache_utils` (which loads `hqq`, `torch._dynamo` and Triton when
  `hqq` is installed); the cache probe runs on first use.
- The `ECONOMIZE_*` environment variables (`ECONOMIZE_FLASH_PREFILL`, `ECONOMIZE_FLASH_DECODE`,
  `ECONOMIZE_HUB_KERNELS`, `ECONOMIZE_SLOT_GATHER`) are documented as debug overrides of kernel paths that do not
  change results; options belong to the typed config of their technique.

### Fixed

- The `quant` extra accepts compressed-tensors 0.17, the version vLLM 0.30 pins, so `economize[quant,vllm]`
  installs. The FP4 export and its tests run on 0.17 and 0.19.

- AWQ quantizes fp16 weights in fp16 arithmetic, as llm-awq does: the scale search and the clip search score the
  weights rounded to their dtype, and the integer grid fits and rounds in fp16. AWQ INT3 g128 on Llama-2-7B now
  reaches WikiText-2 perplexity 6.239 ± 0.011 over three calibration seeds (paper 6.24, before 6.309), INT4 5.606.
  bf16 and fp32 weights keep float32 arithmetic.
- The default configs of `teal`, `cats` and `dejavu` saved nothing: the former default `backend="dense"` only masked
  the activations while the transformers support entry reported REAL.
- KnapSpec no longer hits an illegal memory access after searching more than `max_graphs` skip sets. The first
  `max_graphs` skip sets per decoder cache are graphed and later ones draft eagerly, no graphed step is reset in the
  middle of a generation, and latency measurement times sublayers eagerly instead of capturing a CUDA graph.
- MInference prefill falls back to smaller Triton tiles when the device's shared memory cannot hold the tuned tile
  (L40, A6000).
- The ONNX graph writer refuses non-integer zero points instead of rounding them.
- Fused slot gathers (tree compaction, speculation adoption) launch on the device of their buffers, so two-GPU
  speculative-speculative decoding with CUDA graphs no longer hits an illegal memory access, and the pointer tables
  that captured graphs read stay alive as long as their buffers.
- The attention kernels run in Triton's CPU interpreter (`TRITON_INTERPRET=1`): the interpreter cannot call
  libdevice, so the round-to-nearest helpers of the decode, MInference and KIVI kernels are plain operators there,
  and the Quest kernel no longer masks a block with a scalar bool.
- The Gemma-4 assistant drafter loads on transformers 5.23, which cannot build an assistant whose layers all reuse
  cache entries (huggingface/transformers#50316), and Gemma-4 finds its context layers and KV-sharing sources from
  `is_kv_shared_layer`, since 5.23 sets `store_full_length_kv` only on the last producer of each layer type.
- Attention taps and the SDPA guard see one query head per head on transformers 5.23, which folds the query heads of
  a single-token grouped-query call onto the K/V heads (`pack_gqa`): the guard repeats K/V for such calls, so
  KV eviction scores, the sparse-KV draft and watched and unwatched decoding agree bit for bit again.
- The vLLM linear methods of `teal` and `lowrank` also run on CPU tensors on a GPU host: vLLM registers a custom op
  for the platform's dispatch key only, so the ops are registered for CPU as well.
- The SDPA guard copies the K/V heads it repeats: with one K/V head the repeat was a stride-0 view, and PyTorch
  2.13's memory-efficient CUDA kernel returns wrong masked outputs for such K/V at head dim > 128.
- `economize.backend_support` no longer imports `vllm` (and through it `triton`) on a host where vLLM is installed:
  the Marlin, Machete and CUTLASS backends report availability from the installation, and their ops load when a
  model is quantized.
- The 2:4 GPU test asserts the sparse GEMM speed-up only on A100 and H100. On an A6000 the default cuSPARSELt
  kernel is slower than dense, and the weights docs now say so.
- The TEAL CUDA-graph test compares replay and eager outputs within bf16 rounding: the split-K GEMV adds its
  float32 partial sums atomically in a run-dependent order, so bit equality failed intermittently.
- The hybrid cache of the decoders and the training rollout implements `get_conv_state`, `get_recurrent_state` and
  `is_recording_past`, which the linear-attention and Mamba layers of transformers 5.23 read (Qwen3.5, Qwen3-Next,
  Nemotron-H).

## 0.4.0 (2026-11-04)

55 techniques (29 new), 21 training objectives, 46 model types.

### New techniques

- Drafters: `dflash` (DFlash block drafter with z-lab and speculators checkpoint readers), `pard` (parallel
  mask-token draft model), `hydra` (Hydra / Hydra++ sequential heads), `redrafter` (recurrent head with beam trees),
  `kangaroo` (shallow sub-network plus an attention adapter), `knapspec` (sublayer skip sets chosen by a knapsack
  search), `lookahead` (Lookahead decoding as a single-pass tree drafter), `rest` and `suffix_decoding` (retrieval
  over a suffix-array datastore), `placed_draft_model` (a draft model on its own device) and `gemma4_assistant`.
- Dynamic depth: `free`, `dmtd` and `hidden_transfer` as drafting-cycle techniques with their objectives.
- Weights: `littlebit` (bit-packed binary low-rank linears below one bit per weight, with a Triton kernel).
- Weights: `slicegpt` (SliceGPT orthogonal slicing of the residual stream; `rotation="global"` writes a plain
  smaller checkpoint that vLLM and SGLang serve).
- Weights: `width_prune` (structured removal of key/value head groups, FFN channels and residual channels with the
  FLAP, LLM-Pruner and Minitron criteria; uniform widths give a plain smaller checkpoint for vLLM and SGLang, and
  an optional recovery LoRA is merged at export or, with `merge_lora=True`, at attach; `gradient_chunk` bounds
  LLM-Pruner's gradient memory on large models), `depth_prune` method `minitron`, and the `logit_distill` objective
  (distillation of a pruned student from its unpruned teacher; it runs only the teacher model's pass, through
  `TeacherRequest(own_pass=False)` and `LargerTeacher.standalone`).
- Activations: `cats` (CATS threshold sparsity of the gated-MLP activations) and `dejavu` (Deja Vu contextual
  FFN-channel sparsity with trained low-rank predictors and the `dejavu` objective), with a row-masked Triton GEMV
  in the new `MLP_SPARSITY_BACKENDS` registry; HF only (vLLM and SGLang refuse them).
- KV caches: `kivi_fused` (fused KIVI 2/4/8-bit decode kernel), `kv_evict_fused` (compacted SnapKV / H2O-prefill
  cache) and `kv_fp8_fused` (fp8 cache read in place by the economize attention kernel); `kv_evict` gains
  `h2o_prefill` and `pyramidkv` (PyramidKV layer budgets on SnapKV's selection, also under `kv_evict_fused`), and `kv_fp8` gains `scale="tensor"` (calibrated static per-layer scales, saved with the model).
  `duo_attention` (DuoAttention: full cache for retrieval heads, sinks plus a recent window for streaming heads,
  from the reference's trained head patterns or from economize's own gate training, `train_pattern`).
  `quest` (Quest: each decoding query reads only the cache pages whose key bounds score highest, with a Triton
  page-sparse decode kernel under `attn_implementation="economize"`).
  `minference` (MInference: prompts attend over per-head A-shape, vertical-slash or block-sparse patterns fitted at
  prefill, with a Triton sparse prefill kernel under `attn_implementation="economize"`; reads the reference's
  pattern files).
- Objectives: `hass` (HASS on the EAGLE-3 drafter), `step_distill` (default for Hydra and ReDrafter), `free`,
  `dmtd` and `hidden_transfer_kl`.
- `duo_attention_gates` and `train_pattern`: DuoAttention's gate training (per-KV-head gates mixing full and
  streaming attention on a frozen model, final-hidden-state MSE plus an L1 penalty, the reference's `train.sh`
  defaults) writes `full_attention_heads.tsv` and `config.json` in the reference's format; hybrid models gate only
  their global layers. New train data source `PasskeyRetrieval` (the reference's synthetic multi-passkey retrieval,
  seeded and resumable), the `"trapezoid"` schedule, and `Objective.modules()` (objective-owned parameters that
  checkpoints save and resume restores).

### Decoding

- `draft_policy="dynamic_tree"`: EAGLE-2 dynamic draft trees for every drafter that implements tree steps
  (EAGLE-3, early exit, FR-Spec), under CUDA graphs ([docs/dynamic_tree.md](docs/dynamic_tree.md)).
- `draft_policy="sequoia"` (static trees from Sequoia's dynamic program, with the hardware-aware size and depth and
  `decoding.measure_acceptance`) and `draft_policy="specexec"` (SpecExec best-first tree search) for the same
  drafters, under CUDA graphs ([docs/tree_search.md](docs/tree_search.md)). `DecodeConfig.draft_policy_options`
  now stores lists as tuples.
- `magicdec` and `triforce`: long-context self-speculation, the base model drafting on a StreamingLLM or a
  chunk-retrieval view of its own KV cache (full-attention layers only), lossless, with tree steps and CUDA graphs;
  the saving is real on `attn_implementation="economize"` and simulated on sdpa / eager. Not served on vLLM or
  SGLang ([docs/long_context_draft.md](docs/long_context_draft.md)).
- Tensor parallelism: economize decodes transformers `tp_plan` models (`torch.distributed`). The exact path, the
  early-exit drafters (frozen, LoRA and full copy) and chain verification run on the sharded layers,
  lossless against whole-model greedy decoding (tested in fp32 over two CPU processes). CUDA graphs over NCCL
  capture in `thread_local` mode; the two-GPU graphed case is not yet verified on hardware. Replicated technique
  parameters are broadcast from rank 0, layer copies stay sharded, LoRA factors follow the colwise / rowwise plan,
  and checkpoints are saved gathered and loaded by cutting shards. Hook-based splits are frozen only, and SSD refuses
  split models.
- Draft trees on hybrid models: static trees (Medusa, Hydra, ReDrafter, Lookahead, scripted trees) verify on models
  with recurrent layers (tested on Qwen3.5, Qwen3.5-MoE, Qwen3-Next and Nemotron-H). Each recurrent
  layer runs every root-to-node path from a copy of the row's state. Dynamic trees and SSD stay refused there.
- Flex attention: every mask pattern, draft trees included, builds a `BlockMask` for `attn_implementation=
  "flex_attention"` (registered mask format), lossless in fp32.
- CUDA graphs: the whole draft loop as one graph with a fused greedy LM-head kernel, graphed tree verify passes,
  graphed EAGLE-3 draft steps, and graph-safe KV cache wrappers so `kivi`, `kivi_fused`, `kv_fp8_fused` and
  `kv_evict_fused` decode under graphs. Graphs capture on a stream of the inputs' device (multi-GPU graphs were
  empty) with the Python GC off.
- Speculative speculative decoding: CUDA graphs for the target verify and the drafter steps, and SSD with an
  EAGLE-3 drafter on its own device.

### Kernels

- The `economize` attention implementation: a registered decode-attention kernel (split-K, value tiles, shape
  dispatch, gpt-oss sinks, windows), per-call fallback reasons and a per-layer usage log. Long queries (prefill) run
  on vLLM's FlashAttention (FA3 on Hopper, FA2 on Ampere / Ada) when the mask is causal over a prefix.
- `quant` backend `machete` (vLLM's Machete int4 / int8 weight-only GEMM on Hopper; affine int8 refused).
- TEAL backends `triton` (fused-threshold sparse GEMV) and `triton_autotune` (per-shape launch configurations).
- 2:4 pruning storage kernels as a registry (`SEMI_STRUCTURED_KERNELS`) with a per-shape `auto` timing policy.

### Quantization

- `quant` method `hqq` (half-quadratic quantization, calibration-free, real-valued zero points; bit-exact against
  the official `hqq` package). It runs on the `fake` and torchao int4 backends, and `hqq_integer_zero=True`
  exports it to compressed-tensors for vLLM.
- `quant` method `smoothquant` (W8A8: migrates activation outliers into the weights; scales equal the official
  `smooth_ln_fcs`) and the backend option `activations` (`ACTIVATION_SCHEMES`: per-token int8, fp8, int4). Real int8
  GEMMs on torchao (`torch._int_mm`); compressed-tensors exports `input_activations` for vLLM's
  `CompressedTensorsW8A8Int8` / `CompressedTensorsW8A8Fp8`.
- `quant` formats `nvfp4` (E2M1, fp8 scale per 16 weights, fp32 global scale shared by fused shards) and `mxfp4`
  (E2M1, E8M0 scale per 32 weights), bit-exact against compressed-tensors, exported as `nvfp4-pack-quantized` /
  `mxfp4-pack-quantized`. vLLM serves them weight-only on Marlin before Blackwell (memory real, latency declared
  simulated); SGLang refuses them. Backend adapters can declare per-config simulations (`simulation_of`), and the
  `compressed-tensors` backend now declares its in-process path simulated.
- `rotate` (QuaRot Hadamard rotations: value rotation R2 fused into `v_proj` / `o_proj`, online R4 on
  `mlp.down_proj`; an enabler that requires a weight compression). vLLM serves online rotations of
  compressed-tensors maps through `transform_config` on `hadacore_transform`; `quant` methods declare
  `folds_input_scales` (AWQ, SmoothQuant), which online rotations refuse. The HF path runs online rotations with
  `fast_hadamard_transform`, vLLM's HadaCore or a torch butterfly (`HADAMARD_KERNELS`, first available).

### Models

- Quantized bases: bitsandbytes NF4, FP4 and LLM.int8 bases are tested on GPU. Full-copy drafters on a quantized
  base now build their dense copies through the `DENSE_LINEARS` registry (bitsandbytes 4-bit and 8-bit, compressed
  tensors); 0.3 copied the packed 4-bit storage as if it were dense weights and crashed on LLM.int8.
- `SUPPORTED_ATTENTION` includes `flex_attention`.
- EAGLE-3 and MTP drafters are tested on the hybrid families (Qwen3.5, Nemotron-H).
- `width_prune` on Gemma 4 (the new `"gemma4"` entry of `DECODER_LAYOUTS`): FLAP, LLM-Pruner and Minitron remove
  heads and FFN channels with each layer's own head width and key/value head count, also on full-attention layers
  without a value map (`attention_k_eq_v`). Equal query heads and FFN channels across layer types give a plain
  checkpoint with per-layer `num_key_value_heads` overrides. Residual pruning (`hidden_sparsity`), SliceGPT and
  models with KV sharing are refused at validation. A `DecoderLayout` now declares optional maps, a residual-stream
  refusal, a model check and how it writes the pruned widths into the config.

### Serving on vLLM

- `economize.backends.vllm.serving`: a technique adapter registry and plans (`serving.to_vllm`) that export a
  model with its techniques to vLLM, with weight and KV-cache adapters, an extension registry
  (`VLLM_EXTENSIONS`, installed by the plugin) and a refusal with its reason for every technique vLLM cannot run
  ([docs/VLLM_BACKEND.md](docs/VLLM_BACKEND.md)).
- Served drafters: prompt lookup, suffix decoding (`arctic` extra), REST, Lookahead, draft model, PARD, vendor MTP,
  Gemma-4 assistant, EAGLE-3 (also `head="shared"`), FR-Spec, Medusa, Hydra, ReDrafter, DFlash, early exit,
  LayerSkip, Kangaroo, KnapSpec, FREE, DMTD, Hidden Transfer and draft quantization.
- Served compression: quant (Marlin, Machete and torchao weights read back into compressed-tensors checkpoints),
  calibrated fp8 KV scales, TEAL and factored low-rank as economize's linear method, StreamingLLM as an attention
  backend and KV cache manager.
- `examples/benchmark_vllm.py` times vLLM-served combinations per batch size.

### Exports to other runtimes

- `economize.backends.gguf`: GGUF files for llama.cpp written with the `gguf` package (`to_gguf`, extras `gguf` and
  `llama-cpp`), with `quant` codes stored bit for bit as Q4_0 / Q4_1 / Q8_0, a draft model as `--model-draft` and
  prompt lookup; round trips in llama-cpp-python reproduce Hugging Face float32 logits and greedy decoding.
- `economize.backends.onnx`: one ONNX graph with KV-cache inputs in Optimum's naming (`to_onnx`, `load_onnx`,
  extra `onnx`), with int2 / int4 / int8 `quant` codes as `com.microsoft.MatMulNBits`; ONNX Runtime reproduces the
  Hugging Face and quantized economize logits and greedy decoding.
- `economize.backends.mlx`: `mlx_lm` model folders (`to_mlx`, extra `mlx` on macOS), with integer `quant` codes
  packed as MLX affine quantization, a draft model as `--draft-model` and StreamingLLM eviction as `--max-kv-size`;
  format-level tests (MLX itself runs only on Apple silicon).
- `economize.backends.trtllm`: TensorRT-LLM checkpoints (`to_trtllm`, input of `trtllm-build`) with fused
  attention maps, symmetric int4 `quant` codes as `W4A16_AWQ`, a draft model for draft-target speculation,
  Medusa heads as `MedusaForCausalLM`, n-gram speculation for `lookup`, an fp8 KV cache and StreamingLLM
  windows; format-level tests (TensorRT-LLM needs an NVIDIA GPU).
- Each runtime is an `ExportRuntime` with its own adapter registry and a support level for every technique
  (native, densified or unsupported with the reason), reported by `economize.backend_support`
  ([docs/exports.md](docs/exports.md)).

### Fixes

- `generate` with a draft tree (for example `draft_policy="dynamic_tree"`) no longer fails: the
  selector built from history-free logits processors (temperature, top-k, top-p, min-p, typical, epsilon, eta,
  suppressed tokens) now selects and returns distributions for many rows at once.
- DuoAttention's transformers support entry no longer says it saves no compute: the decode kernel of
  `attn_implementation="economize"` skips the streaming heads' evicted entries.
- `tokenize_chats` raises `ConfigError` for a chat template whose generation prompt is no prefix of the rendered
  assistant turn (Gemma 4 opens an empty thought channel there); it used to build a wrong loss mask silently.
- The `width_prune` serving check reads the decoder's widths from the text config, so a pruned multimodal wrapper
  is checked like its text model and a heterogeneous config no longer raises on `head_dim`.
- A drafter and its `GraphedStep` no longer form a reference cycle that kept eager KV caches alive.
- `layer_skip` reuses the warmup's skip policy inside a CUDA-graph capture.
- EAGLE-3 detection ignores speculators checkpoints of other drafter types.
- SVD-LLM frees each Gram matrix after use and whitens in place; tapped attention probabilities are computed in row
  chunks, only for scored queries.
- The `custom_generate` Hub recipe loads checkpoints saved before the rename (`effkit_config.json`,
  `effkit_model.safetensors`), as economize itself does.
- `pooled_cache` raises `ConfigError` for a layer written with the wrong batch size; retrieval and KnapSpec
  argument errors are `ConfigError`.
- AWQ derives its scale groups from each layer's structure when none are registered for the architecture, so
  Gemma 4 (`gemma4_text`) and other new families quantize without a registration.
- Low-rank factorization (`lowrank`, SVD-LLM) releases every replaced dense weight as soon as its factors exist, so
  factorizing 20% of a 31B model fits a 93 GB GPU.
- KnapSpec's latency profile captures its CUDA graphs with the decoder's safeguards (a fresh side stream, garbage
  collection paused, synchronization before the graph is dropped), and the drafter synchronizes before it evicts a
  cached skip-set graph. This addresses an illegal memory access in the first drafted row on H100 and A100.
- The torchao backend warns when a format dequantizes its weights on every eager call (int8 weight-only, and fp8
  without `fp8_activations`), which is slower than bf16 unless the model is compiled.

### Development

- Continuous integration (`.github/workflows/ci.yml`): ruff, the mypy gate and the CPU test suite on Python 3.10 and
  3.12 for every push and pull request, against the CPU builds pinned in `ci/constraints.txt`. The mypy gate
  (`ci/mypy_gate.py`) fails on any finding outside the committed baseline `ci/mypy_baseline.txt`, which only shrinks.
- Golden-tensor tests (`tests/golden`): every technique's logits or decode on a tiny seeded model, compared with
  committed references on CPU; `tests/golden/regenerate.py` rewrites them after an intended change.
- The `vllm` extra is capped at the tested vLLM series (`vllm>=0.30,<0.31`, `TESTED_VLLM` in
  `economize.backends.vllm.plugin`); a test keeps the two and the `all` extra in step.
- The documentation site has an API reference generated from the docstrings (mkdocstrings), a technique table
  generated from each technique's metadata, and a tutorial for writing a technique, run as a test. CI builds the site
  with `mkdocs build --strict`, so a broken link or docstring reference fails the build.

### Documentation

- README, ARCHITECTURE and ecosystem.md describe the 0.4 scope; `docs/drafters.md` documents Hydra, ReDrafter,
  Kangaroo, KnapSpec, Lookahead, REST and suffix decoding; `docs/weights.md` documents LittleBit; `docs/training.md`
  lists every registered objective.

### Removed

- The research-code checkpoint readers and cost-log export deprecated in 0.3.0 at their old paths
  (`economize.techniques.early_exit.formats`, the research-code names of `techniques.medusa.formats` and
  `techniques._drafting`, and the research-code export of `CostLog`). They live in `economize.compat`
  (`cost_events(log)` replaces the export). The EAGLE-3 names in `techniques.eagle3.formats` still warn.

## 0.3.2 (2026-10-11)

- `DecodeConfig(record_distributions=True)` records how closely the drafter's distribution matches the verifier's
  at every drafted position: `DecodeResult.match` holds `[top-1 agreement, KL(verifier || drafter), TV]` per position
  and cycle, aligned with `acceptance`. Both distributions are computed on the same prefix, so the first position is
  the teacher-forced match. Under a sampling selector they are the selector's distributions, and `1 - TV` is the
  acceptance probability of speculative sampling; under greedy decoding they are the softmax. Tokens are unchanged.
  `Draft.logits` holds the drafter's logits per step when recorded, and `economize.decoding.commit.distribution_match`
  computes the three numbers from two sets of logits.
- Docs and README import `LayerSkip` from its technique module (the `economize.train` alias is
  deprecated).

## 0.3.1 (2026-10-11)

Documentation release.

- `docs/examples.md` has a runnable example for every technique and feature: generating and decoding options,
  every drafter, training with every objective and data format, the weight, dynamic-depth and KV techniques,
  combinations, checkpoints, the integrations, benchmarking and extension by registration. `tests/docs/test_examples.py`
  (marked `slow`) runs every block of the page on a CPU.
- `examples/` holds standalone scripts with command-line options: data preparation, generation, lossless
  sampling, drafter training (also under `accelerate launch` and on self-distilled data), weight compression with
  perplexity, a combination of compression, KV quantization and a drafter, benchmarking, a custom predictor and
  objective, and vLLM serving. `tests/examples/test_scripts.py` (marked `slow`) runs them on a CPU, and the docs
  site shows them on the Scripts page.
- The README has a Results section with the lossless speedups of the drafters on Qwen2.5-0.5B (mean and standard
  deviation over three training seeds) and the reproductions of published drafters.
- `mkdocs.yml` builds the documentation as a site (`pip install economize[docs]`, then `mkdocs serve`).
- Fixed a type error in the recording of draft confidences (`DecodeConfig(record_confidence=True)`); behavior is
  unchanged.

## 0.3.0 (2026-10-11)

First release on PyPI. The library was developed as `effkit` and is renamed to `economize`: the import name, the
distribution, the entry-point groups (`economize.techniques`, `economize.formats`, ...), the checkpoint files
(`economize_config.json`, `economize_model.safetensors`) and the exported vLLM drafters all carry the new name.

Checkpoints saved under the old name (`effkit_config.json`, `effkit_model.safetensors`) load as before through the
`"effkit"` checkpoint format. Drafters
exported for vLLM before the rename name the old draft architecture: export them again with
`economize.backends.export_drafter`.

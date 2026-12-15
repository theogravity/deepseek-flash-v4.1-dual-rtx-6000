# The serving image on vLLM main (experimental)

The same serving setup as [`../compose`](../compose), rebuilt on a current vLLM nightly instead of the recipe's pinned one.

**Status: abandoned as a serving option for now.** [`../compose/docker-compose.yml`](../compose/docker-compose.yml) stays on the recipe image.
The port boots, keeps the same KV pool and renders prompts identically (see [Encoder parity](#encoder-parity)), but it was not competitive and
hangs on long prompts (see [Results](#results)); there are also [known gaps](#known-gaps).

## Why

The recipe pins vLLM `nightly-5555a2d8` (2026-10-13); the latest vLLM release is v0.35.0 (2026-12-08). The recipe's 12 vLLM patches drift quickly:

| Patch series applied to | Result |
|---|---|
| vLLM a week after the pin, plain `patch` | 7 of 12 apply |
| vLLM from early November, plain `patch` | 1 of 12 applies |
| vLLM main (2026-12-14), plain `patch` | 1 of 12 applies (11 fail) |
| vLLM main, 3-way merge (cherry-pick, 13 commits) | 7 apply cleanly, 6 conflict (33 conflict blocks, ~490 lines) |

## What is in the image

| Part | Version |
|---|---|
| Base | `vllm/vllm-openai:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (vLLM main, 2026-12-14) |
| Runtime in the base | Python 3.14, torch 2.14.0+cu132, FlashInfer 0.7.6.post1, Triton 3.8, nvcc 13.2, lmcache 0.5.8 |
| vLLM patches | [`vllm-series.diff`](vllm-series.diff): the recipe's series ported (table below) + this repo's NVMe Engram and `x-api-key` patches |
| LMCache fix | [`lmcache-distinct-specs.py`](lmcache-distinct-specs.py) (see [LMCache](#lmcache)) |
| EXL3 plugin | vllm-exl3 `d3cfd394` + the recipe's `exl3-sm120.patch`, unchanged (all its vLLM imports resolve on main; `FusedMoEMethodBase` only gained a non-abstract method) |
| ExLlamaV3 | `5be88657`, built for sm_120a against torch 2.14 |
| Helpers | sfxnz's `docker/patch` helpers, clang-18 (for `cpuexp/build.sh`), CUDA sparse/solver headers |

No separate LMCache image is needed: lmcache ships in the base.

## Build and run

Needs the 1214 pack downloaded as in [`../docs/INSTALL.md`](../docs/INSTALL.md) step 2, and `compose/.env` set up as in its step 7. No GPU needed for the builds.

```bash
cd ~/src/deepseek-flash-v4.1-dual-rtx-6000         # this repo
export RECIPE=/mnt/models/dsv41-flash-1214-exl3/recipe
env -u SHELLOPTS bash vllm-main/build.sh            # image dsv41-flash-vllm-main-sm120 (env: TAG, BASE, BUILD_MEM 24g, BUILD_CPUS 12, MAX_JOBS 6)
env -u SHELLOPTS bash vllm-main/build-kernels.sh    # kernels + CPU runtime into ~/.cache/dsv41-vllm-main-build
(cd compose && docker compose down)                 # same container name and port 8001: stop the recipe-image server first
(cd vllm-main && docker compose --env-file ../compose/.env up -d)
```

- The build log should print `vllm patches ok`, `vllm_exl3 ok` and `exllamav3 ok`.
- Going back: `(cd vllm-main && docker compose down)`, then `(cd compose && docker compose up -d)`.
- `env -u SHELLOPTS` is only needed if your shell exports `onecmd` (see INSTALL.md step 3).

## Compose differences from `../compose`

| What | Here |
|---|---|
| Image | `dsv41-flash-vllm-main-sm120` |
| Python paths in mounts | `python3.14` |
| Cache directory | `VLLM_MAIN_CACHE_DIR`, default `~/.cache/dsv41-flash-1214-exl3-vllm-main` |
| Kernel / CPU-runtime builds | `VLLM_MAIN_BUILD_DIR` (default `~/.cache/dsv41-vllm-main-build`) mounted over `/opt/recipe/kernels/build` and `/opt/recipe/cpuexp/build` |
| Mounts kept | `sitecustomize.py`, `exl3_cpu_speedups.py`, `start.sh` |
| Mounts dropped | 1214 encoder, NVMe Engram and auth files (baked into the image); `decoder_replay_layers_skip.py`, `model_state_skip.py`, tokenizer memo (not ported) |
| LMCache connector | `kv_connector_extra_config: {"lmcache.mp.use_vmm_api": false}` |

- **Use a separate cache directory.** The LMCache disk tier is keyed by token prefix only; never share it across images or weights.
- Everything else (window, sequences, chunk, KV pool, CPU experts, all `DS41_*` / `EXL3_*` settings) is unchanged.

## Patch disposition

Recipe series → this port:

| Patch | Result |
|---|---|
| `sm120-fixes` | Ported by hand. Int4 Engram tables re-added to upstream's rewritten Engram storage (new MXFP4/peer/shared code), incl. kernel, allocation and lookup, excluded from `EngramBatch`. The `64*compress_ratio` page rule for the MLA and indexer caches. Empty-batch guard in both MXFP8 linear kernels (uses `layer.output_size_per_partition`). The masked-slot pad fix and capture-safe multi-stream merged cleanly. |
| `v41-engram-post-lifetime` | Dropped: upstream already deletes `previous_post` |
| `pr59585` (DSML finite args) | Applied cleanly |
| `pr61039`, `pr60792` | Dropped: merged upstream |
| `pr61142` (drifted openers) | 1 conflict: kept upstream's `TOOL_START` and `INVOKE_PREFIX` variants |
| `pr62196` (1017 encoder) | Dropped: superseded by the merged #62199 |
| `v41-replay-final-window` (+ the recipe's `model_state_skip` / `decoder_replay_layers_skip` mounts) | Dropped: upstream has its own far-chunk trim (#65524). Upstream disables it when the model accepts multimodal input, which it does here (vision on); Diffbot's version handled images. See [Known gaps](#known-gaps). |
| `v41-encoder-api`, `v41-namespaces-thinking`, `v41-1214-arg-grounding` | Re-implemented on upstream code, same `VLLM_DS41_*` names and defaults (list below). Upstream now has its own escape/segment encoding (#68468), tool search, deferred tools and `add_generation_prompt` / `continue_final_message` (#62729). |
| `v41-parser-strict-dsml` | Ported: merged with upstream's streaming string-argument extender (#58780); strict mode got a strict extender |
| `v41-indexer-chunked-decode` | Dropped: only for Diffbot's 8-GPU profile |

This repo's patches:

| Patch | Result |
|---|---|
| [`engram-nvme`](../patches/engram-nvme) (`engram.py`, `ep_weight_filter.py`) | 3-way merged onto upstream; the model-free `test_nvme_lookup.py` passes bit-exact on the new image |
| [`api-auth`](../patches/api-auth) | 3-way merged onto upstream |

Encoder switches re-implemented (all default on in the compose file):

- `EFFORT_ALIASES`, `API_TOOLS`, `API_SYSTEM`, `DEVELOPER_AS_SYSTEM`, `RESPONSE_FORMAT`, `TOOL_CHOICE_NONE`, `SYSTEM_TURN`
- `API_SYSTEM_CLEAN`: strips Claude Code's Anthropic billing header (matters for Claude Code prefix caching)
- `NAMESPACES`: incl. the protocol fields and Responses-API namespace tools
- `THINKING_PRECEDENCE`: renderer and parser
- 1214 grounding tokens in assistant tool-call arguments
- Not ported: `SEGMENT_ENCODE` (upstream encodes segment-wise itself) and the tokenizer memo. `VLLM_DS41_SEGMENT_ENCODE` and
  `VLLM_DS41_REPLAY_FINAL_WINDOW` stay in the compose file but do nothing on this image.

## Encoder parity

[`../bench/encoder_parity.py`](../bench/encoder_parity.py) sends a fixed corpus of 50 requests and records the prompt each server rendered:

- 46 chat requests with `max_tokens 1` and `return_token_ids` (system/developer roles, billing header, tools, tool history, efforts,
  namespaces, response formats, control-token and grounding injection, images, inline system messages, ...); compared by prompt token IDs
- 4 Anthropic `/v1/messages` requests; compared by input token count
- Reference: the recipe image (`../compose`)

| Candidate | Identical to the reference |
|---|---|
| Stock vLLM nightly-44d15cc4 (no patches) | 33/50 |
| This port, GPU-less `vllm launch render` server | 49/50 |
| This port, live server | 49/50 |

The one difference (`system_then_assistant`, `continue_final_message=true`) is a fix: the recipe image wrongly appended
`<｜end▁of▁sentence｜>` there; upstream #62729 fixed it.

## LMCache

- LMCache 0.5.8 (and 0.6.0rc1) read `KVCacheGroup.distinct_specs`, which vLLM added in #61452 and removed in #71176 (2026-12-13, in this base).
  `lmcache-distinct-specs.py` patches LMCache to fall back to `dict.fromkeys(kv_cache_specs.values())`, which is what the removed property returned.
- The new vLLM LMCache connector defaults to the VMM path. That path needs vLLM's extensible KV cache, which refuses a fixed `--kv-cache-memory`.
  The compose file keeps the legacy CUDA IPC path (`lmcache.mp.use_vmm_api: false`), so `expandable_segments` stays off as in `../compose`.
- The VMM path would allow `expandable_segments` again (~1.5 GiB of allocator slack back); not tested.

## Kernels and CPU runtime

- The recipe's kernels and CPU runtime must be rebuilt for torch 2.14 / Python 3.14. [`build-kernels.sh`](build-kernels.sh) copies the
  recipe's `kernels/` and `cpuexp/` sources to `~/.cache/dsv41-vllm-main-build` (`VLLM_MAIN_BUILD_DIR`) and builds there, so the builds inside
  the pack's `recipe/` stay usable by the recipe image.
- Built: `xmoe`, `xmoe_bulk`, `xmoe_do`, `xmoe_do_i8`, `fp8ar`, `rowtopk`, and the CPU runtime.
- Not built: `sparse_mla_epilogue` and `mxfp8_pingpong`. Only the recipe's 2026-11-23 revision uses them, and the epilogue patch targets FlashInfer 0.7.0.

## Boot check

Verified on our machine with the compose file in this directory:

- All runtime hooks install: `DS41_*` dense GEMV / one-copy, WOA FP8, FP8 `lm_head`, embed host, fused decode, CAR, fp8ar, rowtopk,
  xmoe flat, `xmoe_do_i8` decode-once, CPU host experts (integrate3), NVMe Engram (×4).
- KV pool: 2,769,546 tokens, identical to the recipe image.
- API key checks: 401 without a key, 200 with `Authorization: Bearer`, 200 with `x-api-key`; `/health` 200 (not key-protected).

## Known gaps

- **Replay trim with vision:** upstream's far-chunk trim (#65524) turns itself off for multimodal models, and vision is on here. Whether this
  costs prefill speed is untested (see [Results](#results)).
- **The recipe's 2026-11-23 revision is not ported** (its kernels are not built either).
- **LMCache VMM path untested** (see [LMCache](#lmcache)).
- **Tokenizer memo not ported.** On the recipe image it is on together with the layer skip (6–9% faster prefill for the pair, [`../docs/TUNING.md`](../docs/TUNING.md)).

## Results

**Abandoned for now; the recipe image stays the serving image.**

- **Performance:** only the first pass of the planned three-pass comparison ran. It was not competitive with the recipe image, and the run then hung (below).
- **Hang at a ~196k-token prompt:**
  - Both workers stuck in `cuKernelSetAttribute` inside cuBLAS 13.4 `cublasGemmEx`, called from exllamav3's hgemm on the EXL3 prefill path.
  - GPUs idle, no Xid; vLLM's RPC timeout fired after 300 s.
  - Reproduced on a fresh boot with a different prefill chunk.
  - Likely cause (unconfirmed): a GIL deadlock between that cuBLAS call and the NVMe Engram Python host function. A standalone repro also hung on the old image.
- **Untested hypotheses for the slowness:** the vision-disabled replay trim (see [Known gaps](#known-gaps)), breakable CUDA graphs, the layer skip.

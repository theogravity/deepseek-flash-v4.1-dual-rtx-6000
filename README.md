# DeepSeek V4.1 Flash 1214 on 2× RTX PRO 6000 (Blackwell)

How to run [DeepSeek V4.1 Flash 1214](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000) (Diffbot's EXL3 3-bit
pack of DeepSeek's 1214 weights) on **two RTX PRO 6000 Blackwell cards**, tuned for **up to 6 concurrent long-context agents** (512k max context, compaction at 400k),
with an API key, a RAM + disk prompt cache and measured numbers. Running the 1017 pack? See [Migrating from the 1017 pack](#migrating-from-the-1017-pack).

> **Want more speed? Try [White Whale](https://github.com/theogravity/white-whale).** It's my native Rust + CUDA engine for this
> same 1214 pack. On 2× RTX PRO 6000 with 256 GB of RAM it decodes 25–118 % faster than this vLLM stack
> ([benchmarks](https://github.com/theogravity/white-whale#headline-benchmarks)); hosts with 192 or 128 GB of RAM run it too,
> with slower cold prompts ([smaller hosts](https://github.com/theogravity/white-whale#hosts-with-192-or-128-gb-ram)). It runs
> from a published Docker image in a few commands ([quick start](https://github.com/theogravity/white-whale#run-without-cloning)).

![Qwen 3.8 Flash Next NVFP4 (xhigh) vs DeepSeek 4.1 Flash EXL3 (max), side by side](docs/images/qwen-vs-deepseek.png)

**Host RAM: about 77 GiB for vLLM (measured) plus the LMCache RAM tier you choose. Estimated minimum ~96–112 GiB, recommended 128 GiB; we only ever
ran it on 246 GiB.** The stock recipe pins ~230 GiB and does not fit on a 246 GiB host. Breakdown and reasoning:
[`docs/TUNING.md`](docs/TUNING.md#host-ram-requirements).

**What we changed on top of Diffbot's recipe:**

- **Engram tables served from NVMe** instead of pinned in RAM: the 103 GiB of lookup tables stay in the checkpoint shards and only the rows each step needs are read
  (bit-exact with the stock kernel, works inside the decode CUDA graph). Pinned memory drops from ~230 GiB to ~77 GiB.
- **32-thread gather for those reads** (vLLM sets torch to one thread when serving): prefill went from ~1–1.4k to ~10k tok/s.
- **LMCache with RAM + disk tiers** (48 GiB / 128 GiB): a 1M-token prompt evicted from the GPU restores in ~2–3 s instead of ~109 s of prefill, and the disk tier survives restarts.
  Entries are only ~1.8 KB per token, so a small RAM tier goes a long way.
- **CPU host-experts for decode only:** decode +12–17% (prefill on the CPU pools measured 15–30% slower, so it stays off).
- **Diffbot's 2026-11-09 recipe update, selectively:** its layer skip and tokenizer memo are on (prefill 6-9% faster); thread isolation and the fixed MXFP8 tile are off because
  they measured slower with the NVMe gather ([ablation](docs/BENCHMARKS.md#prefill-1017-pack)).
- **Diffbot's 2026-11-14 CPU-runtime revision, selectively:** the new `xmoe_bulk` decode kernel, the plugin module and its small prefill/fat-path changes are on (decode +2-3% over the 11-09 setup, which is
  within noise; a 498k prefill 4% faster; six concurrent 404k 197 s -> 187 s, all on the 1017 pack); its Engram-`wkv` replication and mHC overlap are off because a 498k prefill took 1.8x as long with them at our prefill chunk of 8192
  ([details](docs/TUNING.md#6b-the-cpu-runtime-revision-of-2026-11-14-what-is-on-and-what-is-off)).
- **Kept the 512-slot VRAM expert cache:** removing it to grow the KV pool made decode 2.3× slower with a 10-core-per-GPU CPU pool.
- **512k window, 6 sequences, prefill chunk 8192:** a 2.77M-token fp8 KV pool (5.3× a full request, so six 400k sessions stay on the GPU). The smaller chunk frees ~3.2 GiB of
  VRAM per card at the cost of ~10–20% single-stream cold-prefill speed; decode is unchanged.
- **Prefix-cache fix for Claude Code:** a LiteLLM callback that folds Claude Code's inline `system` messages into user text. Without it real sessions hit only 13–29% of the
  prefix cache (6,144 tokens per request); with it 94.7–99.6% on later turns, and the recomputed share of prompt tokens falls from 72% to 11% ([details](docs/TUNING.md#claude-code-and-inline-system-messages-read-this-if-you-use-claude-code)).
- **API key:** `--api-key` plus a small auth patch so clients that send `x-api-key` (LiteLLM's `anthropic/` provider) work; `/health` stays open for healthchecks.
- **LMCache-compatible memory settings:** `expandable_segments` off, `SYS_PTRACE` + `seccomp=unconfined`, an LRU eviction block on the disk tier.
- **Sandboxed validation:** the recipe's quality suite runs HumanEval programs in a no-network container instead of on the host.

This repo is the set of changes, patches, configuration and measurements we needed. It does **not** contain the model or the recipe; you download those from the
Hugging Face repo above. Everything here was developed and measured on one machine, so treat the numbers as a reference point, not a guarantee.

## Where each change lives

| Change | Where |
|---|---|
| Engram tables on NVMe, 32-thread gather | [`patches/engram-nvme`](patches/engram-nvme) |
| LMCache server launcher, derived image | [`patches/lmcache`](patches/lmcache) |
| `x-api-key` support for the API key | [`patches/api-auth`](patches/api-auth) |
| Claude Code prefix-cache fix (LiteLLM callback) | [`examples/litellm_fold_inline_system.py`](examples/litellm_fold_inline_system.py) |
| Serving config (window, sequences, chunk, KV pool, CPU experts, expert cache, memory settings) | [`compose/docker-compose.yml`](compose/docker-compose.yml) |
| Measurements, sandboxed quality suite | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), [`bench/`](bench) |

## Results (our machine)

Threadripper PRO 9965WX (24 cores, CPU socket power cap 225 W), 8×32 GiB DDR5-5600, two RTX PRO 6000 (96 GB, stock clocks, 600 W limit), PCIe 5 NVMe.
1214 pack, three passes of the same suite on 2026-12-14 (ranges are over the passes), against the 1017 pack's November numbers.

| | 1214 pack (2026-12-14, 3 passes) | 1017 pack (November) | Delta |
|---|---|---|---|
| Cold prefill, time to first token @16k tokens | 1.15–1.17 s | 1.36 s | −14 to −15 % |
| … @60k tokens | 4.24–4.33 s | 5.00 s | −13 to −15 % |
| … @196k tokens | 13.98–14.15 s | 15.66 s | −10 to −11 % |
| … @505k tokens | 38.27–39.52 s | 41.6 s | −5 to −8 % |
| Decode, 1 stream (greedy code edits) | 283–285 tok/s | 282 tok/s | +0 to +1 % |
| Aggregate decode, 4 streams | 588–629 tok/s | 518 tok/s | +14 to +21 % |
| Aggregate decode, 6 streams | 638–682 tok/s | 557 tok/s | +15 to +22 % |
| Six concurrent ~404k-token requests, cold (2.4M tokens) | 179–182 s | 187 s | −3 to −4 % |
| Same six, repeated (GPU / LMCache hit) | 2 s | 2 s | same |
| GSM8K-200 (greedy, thinking off) | 98.5 % | 98.5 % | same |
| HumanEval-164 (greedy, thinking off, sandboxed) | 98.2 % | 97.0 % | +1.2 points |
| GPU KV pool | 2.77M tokens (5.3× a full 512k request) | same | same |

Negative deltas are faster for times; positive deltas are faster for decode.

- **Host settings:** both columns use a 225 W CPU socket cap. 1214 ran at stock GPU clocks; the 1017 runs used +350 MHz core / +4000 MHz VRAM offsets.
- **Page cache:** each 1214 pass started with ~30 GiB of each 51.6 GiB Engram shard in the OS page cache; with an empty page cache the 505k prompt took 38.3–39.0 s.
- **1017 sources:** decode, six-way and quality from the 2026-11-14 revision (measured 2026-11-15); the per-length prefill times from the 2026-11-09 run (not re-run after 11-14).
- **Not re-run on 1214:** restore of a 1M-token prompt evicted from the GPU (1.9 s from RAM, 2.7 s from disk, 109 s cold) and the 20-minute six-worker soak (105 requests, 0 errors, no VRAM drift).

Per-pass tables, method and caveats: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#1214-pack-current-measured-2026-12-14).

## Requirements

- Two RTX PRO 6000 Blackwell Workstation (sm_120, 96 GB each) with working peer-to-peer between them, and a CUDA 13-capable driver (tested 615.71.09). Other cards are untested.
- Host RAM: ~77 GiB for vLLM (measured) + the LMCache RAM tier you choose (48 GiB in the compose file; 8–16 GiB is plenty for a few sessions) + OS.
  **Estimated minimum ~96–112 GiB, recommended 128 GiB; we only ever ran it on 246 GiB**, where the spare RAM acts as page cache for the Engram tables.
  Breakdown and reasoning: [`docs/TUNING.md`](docs/TUNING.md#host-ram-requirements).
- Linux (tested: Ubuntu 26.04), Docker with the NVIDIA container toolkit, `hf` CLI. About 500 GiB of disk: 322 GiB model, ~36 GB of Docker images,
  up to 128 GiB of cache; a fast NVMe for the model directory and the cache directory.
- A CPU with AVX-512 (F/BW/VNNI/VBMI/VBMI2) for the optional CPU host-expert runtime; ≥180 GB/s read bandwidth is the recipe's threshold.

## Quick start

A fuller, step-by-step version with prerequisite checks, timings and what a healthy boot looks like is in [`docs/INSTALL.md`](docs/INSTALL.md); every knob and the troubleshooting table are in [`docs/TUNING.md`](docs/TUNING.md).

```bash
# 1. model + recipe (upstream, not in this repo; 332 GB)
hf download diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000 --local-dir /mnt/models/dsv41-flash-1214-exl3
R=/mnt/models/dsv41-flash-1214-exl3/recipe
# 2. build the recipe image, its kernels and the CPU runtime (run by path, from another directory)
TAG=dsv41-flash-1214-exl3-3bpw-sm120 BUILD_MEM=24g BUILD_CPUS=12 MAX_JOBS=6 bash $R/docker/build.sh   # TAG: the script's default is still the 1017 name; built it for the 1017 pack? `docker tag` instead (see Migrating)
MAX_JOBS=6 bash $R/kernels/build.sh                              # eight kernels, ~6 min
bash $R/cpuexp/build.sh
# 3. derive the LMCache image from it
bash patches/lmcache/build_image.sh
# 4. configure and start
cp compose/.env.example compose/.env      # set API_KEY, and MODEL_DIR / CACHE_DIR / GPU_A / GPU_B if needed
(cd compose && docker compose up -d)
# 5. check (about 5 minutes later)
export API_KEY=<the key you put in compose/.env>
curl -s -H "Authorization: Bearer $API_KEY" localhost:8001/v1/models
bash bench/run_quality.sh                  # the recipe's validation suite, sandboxed
```

The patches were generated against the image that the recipe's `docker/build.sh` produced on 2026-11-08 (vLLM nightly `5555a2d8`);
the 1214 recipe's `docker/build.sh` is byte-identical, so it builds the same image and the patches apply unchanged.
If the recipe or its pinned vLLM changes, regenerate them with the `apply_patch.py` in each patch directory; they refuse to run if
the code they patch has moved.

## Migrating from the 1017 pack

If you set this up for the 1017 pack, the image, the three patched vLLM files and the LMCache image are reused (the images get the 1214 tag names, `dsv41-flash-1214-exl3-3bpw-sm120` and `dsv41-flash-1214-exl3-3bpw-sm120-lmcache`; same image ids). What changes: the checkpoint
directory, the kernel and CPU-runtime builds (they live inside the pack's `recipe/`), the host-expert plan and one encoder file that the
compose file now mounts from the recipe, and **the cache directory**. Details and the reasons: [`docs/TUNING.md` §8](docs/TUNING.md#8-the-1214-pack-2026-12-14-what-changed-and-how-to-switch).

```bash
# 1. the 1214 pack, next to the old one (332 GB; keep the 1017 directory if you want to switch back)
hf download diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000 --local-dir /mnt/models/dsv41-flash-1214-exl3
R=/mnt/models/dsv41-flash-1214-exl3/recipe
# 2. the same images under the 1214 names (no rebuild: the 1214 docker/build.sh is identical), then kernels and CPU runtime in the new recipe/
docker tag dsv41-flash-1017-exl3-3bpw-sm120 dsv41-flash-1214-exl3-3bpw-sm120
docker tag dsv41-flash-1017-exl3-3bpw-sm120-lmcache dsv41-flash-1214-exl3-3bpw-sm120-lmcache
MAX_JOBS=6 bash $R/kernels/build.sh      # eight kernels now, ~6 min
bash $R/cpuexp/build.sh
# 3. this repo at the 1214 version, and the server
git pull                                 # compose/docker-compose.yml: new MODEL_DIR / CACHE_DIR defaults, plan-1214, encoder mount
(cd compose && docker compose down)      # stops the 1017 server (up to 4 minutes)
$EDITOR compose/.env                     # only if you had set MODEL_DIR or CACHE_DIR: point them at the NEW directories
cp -a ~/.cache/dsv41-flash-exl3/{flashinfer,tilelang,torch,triton} ~/.cache/dsv41-flash-1214-exl3/   # optional: kernel JIT caches, saves a few minutes on the first boot
(cd compose && docker compose up -d)     # ~5 min to healthy
# 4. check (step 8 of docs/INSTALL.md): the boot log shows "Engram table served from NVMe" four times, bash bench/run_quality.sh passes
```

- **Never point the 1214 server at the 1017 cache directory.** `CACHE_DIR` holds the LMCache disk tier, which is keyed by token prefix only: a
  tier written by the 1017 weights would be restored for the 1214 weights without any error. The compose default moved from `~/.cache/dsv41-flash-exl3`
  to `~/.cache/dsv41-flash-1214-exl3` for that reason; if you override `CACHE_DIR`, use a fresh directory. Copying only the kernel JIT
  subdirectories (`flashinfer`, `tilelang`, `torch`, `triton`) is safe; `lmcache/` is not.
- The served model name, the port, the API key and the LiteLLM entry are unchanged, so clients need no change.
- Going back: `git checkout 1017-pack` (or set `MODEL_DIR=/mnt/models/dsv41-flash-exl3`, `CACHE_DIR=~/.cache/dsv41-flash-exl3`, the 1017 plan, and
  drop the encoder mount, see TUNING §8), then `docker compose down && docker compose up -d`.
- Deleting the 1017 pack afterwards: `rm -r /mnt/models/dsv41-flash-exl3 ~/.cache/dsv41-flash-exl3` (322 GiB + the old cache). The images stay; the old 1017 tags can go with `docker rmi dsv41-flash-1017-exl3-3bpw-sm120-lmcache dsv41-flash-1017-exl3-3bpw-sm120` (only removes the tags while the 1214 tags point at the same ids).

## Repo layout

```
compose/        docker-compose.yml (the whole serving config, commented) and .env.example
patches/
  engram-nvme/  NVMe-backed Engram tables: patcher, patched files, diff, model-free GPU test
  lmcache/      LMCache server launcher (container entrypoint) and the derived-image script
  api-auth/     vLLM auth that also accepts x-api-key
bench/          decode / prefill / concurrency / soak / interference / LMCache-restore scripts and the sandboxed quality suite
docs/           INSTALL.md (step-by-step install and build), TUNING.md (tuning table, troubleshooting), BENCHMARKS.md (methodology and results)
examples/       LiteLLM model entry
LICENSES/       third-party license texts
```

## Known limits

- One machine, one workload mix. Decode numbers are for greedy code-edit prompts; free-form creative text at temperature 0.6 measured
  about 3× lower because speculative decoding accepts fewer drafts.
- Caching is prefix-only (vLLM's prefix cache plus LMCache): appended text is cheap, but a change near the start of a prompt recomputes everything after it ([`docs/TUNING.md`](docs/TUNING.md#4b-caching-what-is-reused-and-what-is-not)). Clients that put `system` messages inside the conversation (Claude Code does) break it unless the inline-system fold in `examples/` is in front of the server.
- Under saturation, small requests queue behind huge cold prefills (vLLM schedules FIFO); sessions already decoding are not slowed.
- Cold prefill is ~10–30% slower than with the recipe's 16384 chunk; that is the price of the larger KV pool (see the tuning table for
  the alternatives, including a 1M-token-window variant).
- The headline benchmarks are greedy (quality with thinking off, performance at the server's default effort). A separate max-effort run on the 1017 pack at the model card's sampling (temperature 1.0, top_p 0.95) gave GSM8K 97.5%, HumanEval 98.8%, and ~300 tok/s aggregate on reasoning text because speculative decoding accepts 48% of drafts instead of 81% ([details](docs/BENCHMARKS.md#max-effort-model-card-sampling-benchmaxeffortsh-1017-pack)).
- Quality beyond the recipe's suite (GSM8K / HumanEval / needles / tool calls / images) is not measured; there is no long-horizon agentic eval.
- LMCache's docs list speculative decoding as unvalidated; it works here with the recipe's DSpark head, but you are off the beaten path.

## Credits and licenses

This is an independent write-up, not affiliated with Diffbot, DeepSeek, vLLM or LMCache. The model pack, recipe, kernels and the
CPU runtime are Diffbot's ([MIT](LICENSES/Diffbot-recipe-MIT.txt)); [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0) is
patched in three places; [LMCache](https://github.com/LMCache/LMCache) (Apache-2.0) provides the cache server. Files in this repo
that are modified copies of upstream code are listed in [`NOTICE.md`](NOTICE.md). Original files here are MIT ([`LICENSE`](LICENSE)).

#!/usr/bin/env bash
# Build the serving image on a current vLLM nightly instead of the recipe's pinned nightly-5555a2d8 (2026-10-13).
# Same contents as the recipe's docker/build.sh, rebased:
#   vllm/vllm-openai:nightly-44d15cc4 (vLLM main 2026-12-14; torch 2.14 cu132, FlashInfer 0.7.6, Python 3.14, lmcache 0.5.8)
#   + vllm-series.diff (this directory): the recipe's vLLM patch series ported to that commit, plus this repo's vLLM patches
#     (NVMe Engram: engram.py + ep_weight_filter.py; x-api-key auth). What was dropped because upstream has it, and how the rest
#     was ported: README.md.
#   + lmcache-distinct-specs.py: the base's LMCache 0.5.8 reads a KVCacheGroup property vLLM removed on 2026-12-13
#   + vllm-exl3 d3cfd394 with the recipe's patches/vllm-exl3/exl3-sm120.patch (unchanged; AGPL-3.0)
#   + ExLlamaV3 5be88657 built for sm_120a against the base's torch
#   + sfxnz's docker/patch helpers in /opt/dsv41-patch, clang-18 (cpuexp/build.sh), CUDA sparse/solver headers (ExLlamaV3)
# Usage: RECIPE=/mnt/models/dsv41-flash-1214-exl3/recipe env -u SHELLOPTS bash vllm-main/build.sh
# Env: TAG (dsv41-flash-vllm-main-sm120), BASE, BUILD_MEM (24g), BUILD_CPUS (12), MAX_JOBS (6).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RECIPE=${RECIPE:?set RECIPE to the pack recipe directory (for patches/vllm-exl3/exl3-sm120.patch)}
TAG=${TAG:-dsv41-flash-vllm-main-sm120}
BASE=${BASE:-vllm/vllm-openai:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8}
VLLM_EXL3_REF=d3cfd394920360d69f820d2dc96f8292a9e10283
EXLLAMAV3_REF=5be886578ec80324c2c715269387be2058724b6e
SFXNZ_REF=460ac89c7df1eea4db8a731f1feb807f1584f359
WORK=${WORK:-$HOME/.cache/dsv41-vllm-main-build}
mkdir -p "$WORK"
[ -d "$WORK/sfxnz-recipe/.git" ] || git clone -q https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark "$WORK/sfxnz-recipe"
git -C "$WORK/sfxnz-recipe" fetch -q origin && git -C "$WORK/sfxnz-recipe" checkout -q "$SFXNZ_REF"
C=${BUILD_CONTAINER:-dsv41-vllm-main-build}; docker rm -f "$C" >/dev/null 2>&1 || true
docker run --name "$C" --memory="${BUILD_MEM:-24g}" --cpus="${BUILD_CPUS:-12}" --entrypoint bash \
  -e VLLM_EXL3_REF=$VLLM_EXL3_REF -e EXLLAMAV3_REF=$EXLLAMAV3_REF -e MAX_JOBS="${MAX_JOBS:-6}" \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -v "$WORK/sfxnz-recipe/docker/patch":/mnt/patch:ro -v "$HERE":/mnt/series:ro -v "$RECIPE/patches/vllm-exl3":/mnt/exl3:ro "$BASE" -lc '
set -euxo pipefail
VP=$(python3 -c "import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))")
cp -r /mnt/patch /opt/dsv41-patch
apt-get update && apt-get install -y --no-install-recommends git patch libcusparse-dev-13-2 libcusolver-dev-13-2 clang-18
cd $VP && patch -p1 --forward --no-backup-if-mismatch < /mnt/series/vllm-series.diff
find $VP/vllm -name __pycache__ -prune -exec rm -rf {} +
python3 /mnt/series/lmcache-distinct-specs.py $VP/lmcache
python3 -c "import vllm.models.deepseek_v41.attention, vllm.models.deepseek_v41.common.engram, vllm.models.deepseek_v41.nvidia.flashinfer_sparse, vllm.parser.deepseek_v4, vllm.parser.deepseek_v41, vllm.renderers.deepseek_v4, vllm.tokenizers.deepseek_v41, vllm.tokenizers.deepseek_v41_encoding, vllm.tool_parsers.utils, vllm.entrypoints.serve.middleware.authenticate, vllm.model_executor.model_loader.ep_weight_filter; print(\"vllm patches ok\")"
git clone -q https://github.com/vcruz305/vllm-exl3.git /opt/vllm-exl3 && git -C /opt/vllm-exl3 checkout -q "$VLLM_EXL3_REF"
cd /opt/vllm-exl3 && patch -p1 --forward --no-backup-if-mismatch < /mnt/exl3/exl3-sm120.patch
python3 /opt/dsv41-patch/fix_vllm_exl3_setup.py /opt/vllm-exl3/setup.py
VLLM_EXL3_NO_CUDA=1 python3 -m pip install --no-build-isolation --no-deps /opt/vllm-exl3
python3 -c "import vllm_exl3; print(\"vllm_exl3 ok\")"
git clone -q https://github.com/turboderp-org/exllamav3.git /opt/exllamav3 && git -C /opt/exllamav3 checkout -q "$EXLLAMAV3_REF"
TORCH_CUDA_ARCH_LIST=12.0a python3 -m pip install --no-build-isolation --no-deps /opt/exllamav3
python3 -c "import torch, exllamav3, exllamav3_ext; assert hasattr(exllamav3_ext, \"exl3_moe\"); print(\"exllamav3 ok\")"
clang++-18 --version | head -1
rm -rf /opt/exllamav3 /opt/vllm-exl3 /var/lib/apt/lists/*'
docker commit --change 'ENV VLLM_PLUGINS=vllm_exl3' --change 'ENV DSV41_ENGRAM_DISK=0' --change 'ENV DSV41_ENGRAM_INT4=1' \
  --change 'ENV VLLM_NO_USAGE_STATS=1' --change 'ENV DO_NOT_TRACK=1' --change "LABEL ds41.vllm.base=\"$BASE\"" \
  --change 'LABEL ds41.vllm.series="recipe series ported to vLLM main + engram-nvme + api-auth (vllm-main/vllm-series.diff, vllm-main/README.md)"' \
  --change 'ENTRYPOINT ["vllm","serve"]' --change 'CMD []' "$C" "$TAG"
docker rm "$C" >/dev/null
docker images "$TAG"

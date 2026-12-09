# Haru-122B Standalone C++20/CUDA Guide

`Haru-Strata` patches upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.19` / `c6f6427d9`) to run `higurashi-ai/Haru-122B-A10B-Preview-GGUF` in pure C++20/CUDA without PyTorch.

## Manual Build Instructions

If you prefer applying the patch manually instead of running `./scripts/apply_and_build.sh`:

Use a CUDA toolkit newer than 12.0 (CUDA 12.0 fails on upstream `iq_kernels.cu`); if a distro `/usr/bin/nvcc` shadows `/usr/local/cuda`, set `CUDACXX=/usr/local/cuda/bin/nvcc`.

```bash
git clone --no-checkout https://github.com/Niko1221/Strata.git Strata
git -C Strata checkout c6f6427d9de9016fd92d13e29740f65625261df7
git -C Strata apply --whitespace=nowarn ../patches/haru-strata.patch

# Configure from repo root (`-S Strata/engine -B Strata/build`)
# Replace 70 with your GPU SM (e.g. 80=A100, 86=RTX 3090, 89=RTX 4090, 90=H100, 120=RTX 5090/PRO 6000)
cmake -S Strata/engine -B Strata/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70"

cmake --build Strata/build \
  --target strata-haru strata_haru_standalone \
  -j"$(nproc)"
```

Output binaries:
- `Strata/build/strata-haru`
- `Strata/build/libstrata_haru_standalone.so`

## Downloading Model Weights

Use selective download so you do not pull all ~246 GiB of quantization variants:

```bash
hf download higurashi-ai/Haru-122B-A10B-Preview-GGUF \
  --include "*.json" "*.safetensors" "voices/*" "NVFP4/*" \
  --local-dir ./Haru-122B-A10B-Preview-GGUF
```

Expected directory layout:
```text
Haru-122B-A10B-Preview-GGUF/
├── config.json
├── codec.safetensors
├── tokenizer.json
├── voices/
└── NVFP4/
    ├── haru-122b-a10b-nvfp4-00001-of-00002.gguf
    ├── haru-122b-a10b-nvfp4-00002-of-00002.gguf
    └── haru-122b-a10b-nvfp4-audio.safetensors
```

## Official Haru React WebUI (Zero PyTorch)

```bash
git clone --branch v0.2.0 https://github.com/higurashi-ai/Haru.git ./Haru
pip install aiohttp numpy sphn soundfile scipy aiortc av

python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --lib ./Strata/build/libstrata_haru_standalone.so \
  --quant NVFP4 \
  --device 0 --peer -1 --threads 3 \
  --lm-head-int8 --host 127.0.0.1 --port 8998
```

`run_haru_webui.py` installs lightweight module shims so `haru.server` runs without importing `torch` (`assert "torch" not in sys.modules`).

## Key CLI & Environment Options

| Option / Env | Default | Description |
| :--- | :--- | :--- |
| `--device N` | `0` | Primary CUDA GPU index |
| `--peer N` | `-2` (auto) | Peer GPU index (`-1` disables peer GPU) |
| `--threads N` | auto | Total CPU threads for host-resident MoE layers (e.g. `3` on 4-core CPUs) |
| `--context N` | `32768` | Maximum context length in frames |
| `--lm-head-int8` | off | Per-row INT8 `lm_head` with exact FP32 stream token rows (saves ~0.7 GiB VRAM) |
| `STRATA_HARU_GPU_LAYERS=N` | auto | Override number of MoE layers placed on the primary GPU |
| `HARU_NO_PROMPT_CACHE=1` | `0` | Disable prompt KV/GDN snapshot caching |
| `STRATA_HARU_MAIN_STREAM_PF=0/1` | auto | Single-GPU streaming prefill of host MoE layers (auto: `T >= 256` with RAM-arena experts; `1` forces on, `0` off) |
| `STRATA_HOST_MMAP=0/1` | auto | Host experts via direct-mmap GGUF instead of a RAM arena (auto when RAM headroom < 12 GiB; with 64 GB RAM a 32 GB card stays on the faster arena, a 24 GB card uses direct-mmap) |

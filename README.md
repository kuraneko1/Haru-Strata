# Haru-Strata

A clean, **Haru-only patch set** on top of upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.19` / `c6f6427d9`) enabling **100% lossless, zero-PyTorch, pure C++20/CUDA** real-time full-duplex speech inference for [`higurashi-ai/Haru`](https://github.com/higurashi-ai/Haru) (`Haru-122B-A10B-Preview-GGUF`).

> **Unofficial Community Patch**: `Haru-Strata` is an independent project not affiliated with `Niko1221`, `higurashi-ai`, Alibaba Cloud, Microsoft, or Kyutai. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Why Haru-Strata? (Comparison with Official & Community Engines)

| Feature | `vLLM-Omni` (`haru_vllm`) | `haru_llama` (Official) | `speech.cpp` | **`Haru-Strata` (This Repo)** |
| :--- | :--- | :--- | :--- | :--- |
| **Zero PyTorch / Zero Python Runtime** | No | No (Audio/LM head in PyTorch) | Yes (ggml C++) | **Yes (Pure C++20/CUDA)** |
| **Native NVIDIA CUDA Kernels + CUDA Graphs** | Yes | LM only (`llama.cpp`) | No (Vulkan / Metal / CPU) | **Yes (`sm_70`..`sm_120`)** |
| **Runs Official GGUF Directly (No Re-conversion)** | No (HF safetensors) | Yes | No (80 GB custom GGUF) | **Yes (`NVFP4` & `IQ2_S-IQ4_XS`)** |
| **Single-GPU Hybrid GPU Streaming Prefill** | N/A (Full GPU only) | No (CPU prefill for host layers) | Vulkan hybrid | **Yes (Double-buffered H2D + GPU MoE)** |
| **Non-P2P Dual-GPU Layer-Split** | TP requires NVLink/P2P | No (single GPU) | No | **Yes (Host-staged `cudaMemcpyPeerAsync`)** |
| **Official React WebUI + WebRTC (Zero PyTorch)** | Yes | Yes (with PyTorch) | Built-in UI | **Yes (Zero-PyTorch + `aiortc` WebRTC)** |
| **Minimum Haru-122B NVFP4 Memory** | 96 GB Blackwell GPU | ~20 GB VRAM + 64 GB RAM | 80 GB total (VRAM+RAM) | **~16–32 GB VRAM + 64 GB RAM (V100–RTX 5090)** |

### Key Engine Optimizations
- **Single-GPU Streaming Prefill (`STRATA_HARU_MAIN_STREAM_PF`)**: Streams host-resident MoE layers into double-buffered 16-expert VRAM staging buffers (`~170 MiB`) overlapped with GPU `native_expert_grouped` execution. Auto-enabled for `T >= 256` prompt prefills when host experts live in the RAM arena (not under direct-mmap, which is auto-selected when RAM headroom is < 12 GiB, e.g. 64 GB RAM with a 24 GB card); `=1` forces it on for `T >= 32`, `=0` disables it.
- **Voice Latent Cache + Prompt Snapshot Cache**: Caches encoded `VibeVoiceCodec` reference latents across character-card changes (0 ms re-encode) and snapshots full KV + Gated DeltaNet states for instant repeated starts.
- **Compact Non-LM Footprint (`~2.06 GiB` VRAM)**: Native CUDA `VibeVoiceCodec`, `MeanFlowHead`, `AudioProjector`, and per-row INT8 `lm_head` with exact FP32 stream-token rows leave maximum VRAM for GPU-resident MoE layers.
- **Low-Latency WebRTC + Official React WebUI**: Supports official `haru.webrtc` (`aiortc` 20 ms Opus + jitter buffer + PLC) and `local` network profile (`133.3 ms` playout start / `60 ms` catchup) with **zero `torch` import**.

## Quickstart

### 1. Patch and build on top of upstream Strata

```bash
git clone https://github.com/kuraneko1/Haru-Strata.git
cd Haru-Strata
./scripts/apply_and_build.sh
```

Outputs:
- `./Strata/build/strata-haru` — Standalone C++20/CUDA CLI + built-in HTTP/WebSocket server
- `./Strata/build/libstrata_haru_standalone.so` — Minimal 4-symbol C ABI shared library

### 2. Download `Haru-122B-A10B-Preview-GGUF` (selective download)

Avoid full `git clone` (~246 GiB). Download only the quantization you need:

```bash
# Recommended NVFP4 (~74 GiB)
hf download higurashi-ai/Haru-122B-A10B-Preview-GGUF \
  --include "*.json" "*.safetensors" "voices/*" "NVFP4/*" \
  --local-dir ./Haru-122B-A10B-Preview-GGUF

# Smaller IQ2_S-IQ4_XS (~50 GiB)
hf download higurashi-ai/Haru-122B-A10B-Preview-GGUF \
  --include "*.json" "*.safetensors" "voices/*" "IQ2_S-IQ4_XS/*" \
  --local-dir ./Haru-122B-A10B-Preview-GGUF
```

### 3. Hardware Recipes

```bash
# Single 24-32 GB GPU (V100 32GB / RTX 4090 / RTX 5090) + 64 GB RAM
./Strata/build/strata-haru \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --quant NVFP4 \
  --device 0 --peer -1 --threads 3 --lm-head-int8 \
  --serve --host 127.0.0.1 --port 8998

# Dual GPU (2x RTX 3090 / 4090 / 5090 / V100 — works with OR without PCIe P2P)
./Strata/build/strata-haru \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --quant NVFP4 \
  --device 0 --peer 1 --lm-head-int8 \
  --serve --host 127.0.0.1 --port 8998

# High-VRAM Single GPU (RTX PRO 6000 96GB / H100 / H200 — all 48 layers in single CUDA Graph)
./Strata/build/strata-haru \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --quant NVFP4 \
  --device 0 --peer -1 --lm-head-int8 \
  --serve --host 127.0.0.1 --port 8998
```

### 4. Official `higurashi-ai/Haru` React WebUI + WebRTC (Zero PyTorch)

```bash
git clone --branch v0.2.0 https://github.com/higurashi-ai/Haru.git ./Haru
pip install aiohttp numpy sphn soundfile scipy aiortc av

python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --lib ./Strata/build/libstrata_haru_standalone.so \
  --quant NVFP4 --device 0 --peer -1 --threads 3 \
  --lm-head-int8 --network-profile local --webrtc auto \
  --host 127.0.0.1 --port 8998
```

## Responsible Use & Licensing

- **Voice Cloning**: When using `--ref-wav` or WebUI voice uploads, only use voices you own or have explicit permission to use.
- **Licenses**: Licensed under the **MIT License** ([`LICENSE`](LICENSE)). Upstream Strata (MIT), Haru / Qwen3.5 (Apache-2.0), VibeVoice (MIT), and frontend assets (MIT / BSD-3-Clause) remain under their respective licenses; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

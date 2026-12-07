### GPU Software, AI Inference & ROCm Runtime Optimization

Undergraduate developer working on GPU systems software and AI inference performance on AMD ROCm: from ISA-level HIP / Triton kernels to a standalone multi-GPU inference engine and Windows HIP runtime (CLR) behavior. Most of the work targets RDNA4 (`gfx1201` RX 9070 XT & `gfx1200` RX 9060 XT).

Apart from the engine below, most of my work lives in upstream pull requests and bug reports, indexed on this page. Every optimization is validated with alternating A/B runs, bit-exactness or KLD checks, and upstream test suites.

---

### Featured Project

#### [gemma4_engine](https://github.com/qweqweewqe7-create/gemma4_engine) — Two-GPU Gemma 4 31B Inference Engine (HIP, Windows)
- **Asymmetric tensor parallelism** across an RX 9070 XT and an RX 9060 XT (~2:1 memory bandwidth), with a per-tensor shard plan tuned so both ranks reach every AllReduce at the same time.
- **AllReduce without GPU P2P:** host-mapped pinned ring with flag polling; decode packets fused with the following post-norm and Q8_1 quantization, prefill AllReduce overlapped with pipelined GEMM compute.
- **Own kernels:** Q4_K / Q6_K GEMV at 95–100% of peak bandwidth, double-buffered FP16 / FP8 WMMA GEMMs with no register spills, WMMA flash attention for prefill and split-KV decode.
- **Serving:** MTP speculative decoding inside the engine (draft top-k on the GPU), `llama-server` integration through a bridge patch, and logit-parity tooling against llama.cpp and FP32 reference kernels.
- **At 64K context, same two cards, vs upstream llama.cpp:** decode 14.9 → 57.1 tok/s (3.8x; 2.6x vs my tuned llama.cpp fork), prefill 114.9 → 60.9 s (1.9x, lossless FP16) or 51.0 s (2.25x) with opt-in FP8 prefill.

---

### Selected Upstream Work

#### HIP/CLR Runtime on Windows (`ROCm/rocm-systems`)
- **[#17666 (Issue + prototype patch)](https://github.com/ROCm/rocm-systems/issues/17666)** — Traced two CLR issues in Windows `hipGraphLaunch`: per-launch `O(N·P·log M)` memory-object lookups for every kernel argument, and a trailing PAL command buffer that is never flushed (explains `ROCm/TheRock#8786`). Prototype CLR patch in a standalone 1,707-node benchmark: graph launch −83.7% (1,592 → 260 µs), exposed GPU host-wait stall −98.8%, launch + sync −31.9%; validated end-to-end on Strata by swapping only the HIP DLL.
- **[#17667](https://github.com/ROCm/rocm-systems/issues/17667)** — Concurrent `hipGraphLaunch` on a helper thread and `hipMemcpyAsync` on a second stream of the same `gfx1201` device triggers HIP error 719 and an `amdkmdag.sys` bugcheck (`0xD1`); isolated the API sequence against a control case and analyzed the kernel minidump.

#### ROCm Composable Kernel (`ROCm/rocm-libraries`)
- **[#12624 (PR)](https://github.com/ROCm/rocm-libraries/pull/12624)** — RDNA4 (`gfx12`) BF16 `D=128` FlashAttention backward: split into Q-major dQ and dK/dV product-dual kernels (~10–12x faster than stock CK, 17–55% faster than PyTorch SDPA on RX 9070 XT). Audited and fixed missing `d_sink` gradient accumulation; validated on `gfx1201` and `gfx1200`.
- **[#12954 (Draft PR)](https://github.com/ROCm/rocm-libraries/pull/12954)** — Extended product-dual `gfx12` FlashAttention backward optimization to `D=32/64`.
- **[#17177 (PR)](https://github.com/ROCm/rocm-libraries/pull/17177)** — Head-dimension-split `gfx12` `D=256` FMHA backward (~9–10x faster than stock CK, eliminating heavy VGPR spills; on par with SDPA).

#### vLLM Semantic Router (`vllm-sr`)
- **[#8016 (PR)](https://github.com/vllm-project/semantic-router/pull/8016)** / **[#7967 (Accepted Feature)](https://github.com/vllm-project/semantic-router/issues/7967)** — Made the `triton_gfx942` fused RMSNorm kernels bit-exact on RDNA4 by following the device's reduction order (`gfx1201` wave32 vs. `gfx942` wave64, `gfx942` assembly unchanged); `d3-edge` answers 1k-token requests ~2x faster. Validated on Windows and Linux ROCm (WSL2); along the way fixed a latent FLA autotune-bucket mismatch in the static-regions gated-delta path, and kept the default-convolution prep on `gfx942` after showing `causal-conv1d` builds for `gfx1201` can fuse its math into FMAs.
- **[#8013 (Merged)](https://github.com/vllm-project/semantic-router/pull/8013)** / **[#7965 (Fixed)](https://github.com/vllm-project/semantic-router/issues/7965)** — Guarded POSIX-only `pwd` import so `vllm-srun` starts on Windows.

#### Diffusion & LLM Inference Kernels (`Comfy-Org`, `Strata`)
- **`Comfy-Org/comfy-kitchen`** — HIP kernel fixes & optimizations:
  - **[#380](https://github.com/Comfy-Org/comfy-kitchen/pull/380)**: Fixed an inline-asm `global_load_b128` / `s_wait_loadcnt` staging race in big-tile INT8 GEMM on ROCm.
  - **[#184](https://github.com/Comfy-Org/comfy-kitchen/pull/184)**: HIP Sol-Attn producer & exact kernel (+37–43% faster, bit-identical).
  - **[#276](https://github.com/Comfy-Org/comfy-kitchen/pull/276)**: Coalesced HIP INT8/SageAttention K/V staging loads (staging 58 → 16 instructions, bit-identical).
  - Also: **[#254](https://github.com/Comfy-Org/comfy-kitchen/pull/254)** (vectorized `rms_adaln`/`rms_rope`), **[#253](https://github.com/Comfy-Org/comfy-kitchen/pull/253)** (INT8 linear op routing), **[#183](https://github.com/Comfy-Org/comfy-kitchen/pull/183)** (ConvRot register transpose).
- **[Comfy-Org/ComfyUI#16404](https://github.com/Comfy-Org/ComfyUI/pull/16404)** — Avoided repeated INT8 QKV weight casts on VBAR fallback (bit-identical).
- **`Niko1221/Strata`** — **[#7712](https://github.com/Niko1221/Strata/pull/7712)**, **[#7713](https://github.com/Niko1221/Strata/pull/7713)**, **[#7724](https://github.com/Niko1221/Strata/pull/7724)**: Windows HIP MoE prefill optimizations (-5% to -25% on short prompts) and host-memory pinning fix.

#### Bug Reports & Root-Cause Reproducers
- **[ROCm/TheRock#7221 (Fixed in Adrenalin 26.9.2)](https://github.com/ROCm/TheRock/issues/7221)** — Isolated a Windows Radeon driver regression where headless RDNA4 GPUs paged out live HIP allocations after ~9.5 s idle; AMD reproduced and fixed it in the kernel-mode driver.
- **[pytorch/pytorch#193658 (Actionable)](https://github.com/pytorch/pytorch/issues/193658)** & **[ROCm/TheRock#9383](https://github.com/ROCm/TheRock/issues/9383)** — Traced TorchInductor autotune negative/zero timings on Windows ROCm down to `hipEventElapsedTime` with a standalone HIP reproducer.
- **[ROCm/rocm-libraries#12126 (Completed)](https://github.com/ROCm/rocm-libraries/issues/12126)** — Reported non-deterministic hipBLASLt heuristic selection causing ~2x text-encoder slowdown on `gfx1201`.
- **[ROCm/rocm-systems#15245](https://github.com/ROCm/rocm-systems/issues/15245)** — Reported Windows CLR `hipHostRegister` mapping across every visible GPU on dual-GPU systems.

#### Delivered Windows ROCm Support (`sorryhyun/anima_lora`)
- **4 Merged PRs**: **[#89](https://github.com/sorryhyun/anima_lora/pull/89)**, **[#98](https://github.com/sorryhyun/anima_lora/pull/98)**, **[#106](https://github.com/sorryhyun/anima_lora/pull/106)**, **[#114](https://github.com/sorryhyun/anima_lora/pull/114)** — Added and maintained first-class Windows ROCm support across ROCm 7.14 / 10.0 / 10.1 and PyTorch 2.13 / 2.14.

---

### Focus Areas
- **Languages & GPU:** C++, Python, HIP, Triton, AMD ROCm / Composable Kernel (WMMA, wave32, LDS layout, VGPR/register pressure, ISA inspection)
- **Systems:** multi-GPU tensor parallelism without P2P, HIP runtime / CLR on Windows (graphs, streams, PAL submission)
- **Workloads:** FlashAttention / SageAttention, INT8 / FP8 quantization, LLM & diffusion inference, PyTorch / TorchInductor
- **Workflow:** AI-native development with coding agents, verified by A/B benchmarking, bit-exactness / KLD checks, and upstream CI

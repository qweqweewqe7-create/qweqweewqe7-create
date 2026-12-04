### GPU Software & AI Inference Performance on AMD ROCm

Undergraduate developer working on AMD ROCm / HIP / Triton kernels, attention backward passes, INT8 inference, and LLM/diffusion runtime optimization — primarily on RDNA4 (`gfx1201` RX 9070 XT & `gfx1200` RX 9060 XT).

Most of my work lives in upstream pull requests and bug reports rather than standalone repositories, so this page indexes the main contributions below. Every optimization is validated with alternating A/B runs, bit-exactness checks, and upstream test suites.

---

### Selected Upstream Work

#### vLLM Semantic Router (`vllm-sr`)
- **[#8016 (PR)](https://github.com/vllm-project/semantic-router/pull/8016)** / **[#7967 (Accepted Feature)](https://github.com/vllm-project/semantic-router/issues/7967)** — Made the `triton_gfx942` fused RMSNorm kernels bit-exact on RDNA4 by following the device's reduction order (`gfx1201` wave32 vs. `gfx942` wave64, `gfx942` assembly unchanged); `d3-edge` answers 1k-token requests ~2x faster. Validated on Windows and Linux ROCm (WSL2); along the way fixed a latent FLA autotune-bucket mismatch in the static-regions gated-delta path, and kept the default-convolution prep on `gfx942` after showing `causal-conv1d` builds for `gfx1201` can fuse its math into FMAs.
- **[#8013 (PR)](https://github.com/vllm-project/semantic-router/pull/8013)** / **[#7965 (Accepted Bug)](https://github.com/vllm-project/semantic-router/issues/7965)** — Guarded POSIX-only `pwd` import so `vllm-srun` starts on Windows.

#### ROCm Composable Kernel (`ROCm/rocm-libraries`)
- **[#12624 (PR)](https://github.com/ROCm/rocm-libraries/pull/12624)** — RDNA4 (`gfx12`) BF16 `D=128` FlashAttention backward: split into Q-major dQ and dK/dV product-dual kernels (~10–12x faster than stock CK, 17–55% faster than PyTorch SDPA on RX 9070 XT). Audited and fixed missing `d_sink` gradient accumulation; validated on `gfx1201` and `gfx1200`.
- **[#12954 (Draft PR)](https://github.com/ROCm/rocm-libraries/pull/12954)** — Extended product-dual `gfx12` FlashAttention backward optimization to `D=32/64`.
- **[#17177 (PR)](https://github.com/ROCm/rocm-libraries/pull/17177)** — Head-dimension-split `gfx12` `D=256` FMHA backward (~9–10x faster than stock CK, eliminating heavy VGPR spills; on par with SDPA).

#### Bug Reports & Root-Cause Reproducers
- **[ROCm/TheRock#7221 (Fixed in Adrenalin 26.9.2)](https://github.com/ROCm/TheRock/issues/7221)** — Isolated a Windows Radeon driver regression where headless RDNA4 GPUs paged out live HIP allocations after ~9.5 s idle; AMD reproduced and fixed it in the kernel-mode driver.
- **[pytorch/pytorch#193658 (Actionable)](https://github.com/pytorch/pytorch/issues/193658)** & **[ROCm/TheRock#9383](https://github.com/ROCm/TheRock/issues/9383)** — Traced TorchInductor autotune negative/zero timings on Windows ROCm down to `hipEventElapsedTime` with a standalone HIP reproducer.
- **[ROCm/rocm-libraries#12126 (Completed)](https://github.com/ROCm/rocm-libraries/issues/12126)** — Reported non-deterministic hipBLASLt heuristic selection causing ~2x text-encoder slowdown on `gfx1201`.
- **[ROCm/rocm-systems#15245](https://github.com/ROCm/rocm-systems/issues/15245)** — Reported Windows CLR `hipHostRegister` mapping across every visible GPU on dual-GPU systems.

#### Diffusion & LLM Inference Kernels (`Comfy-Org`, `Strata`)
- **`Comfy-Org/comfy-kitchen`** — HIP kernel fixes & optimizations:
  - **[#380](https://github.com/Comfy-Org/comfy-kitchen/pull/380)**: Fixed an inline-asm `global_load_b128` / `s_wait_loadcnt` staging race in big-tile INT8 GEMM on ROCm.
  - **[#184](https://github.com/Comfy-Org/comfy-kitchen/pull/184)**: HIP Sol-Attn producer & exact kernel (+37–43% faster, bit-identical).
  - **[#276](https://github.com/Comfy-Org/comfy-kitchen/pull/276)**: Coalesced HIP INT8/SageAttention K/V staging loads (staging 58 → 16 instructions, bit-identical).
  - Also: **[#254](https://github.com/Comfy-Org/comfy-kitchen/pull/254)** (vectorized `rms_adaln`/`rms_rope`), **[#253](https://github.com/Comfy-Org/comfy-kitchen/pull/253)** (INT8 linear op routing), **[#183](https://github.com/Comfy-Org/comfy-kitchen/pull/183)** (ConvRot register transpose).
- **[Comfy-Org/ComfyUI#16404](https://github.com/Comfy-Org/ComfyUI/pull/16404)** — Avoided repeated INT8 QKV weight casts on VBAR fallback (bit-identical).
- **`Niko1221/Strata`** — **[#7712](https://github.com/Niko1221/Strata/pull/7712)**, **[#7713](https://github.com/Niko1221/Strata/pull/7713)**, **[#7724](https://github.com/Niko1221/Strata/pull/7724)**: Windows HIP MoE prefill optimizations (-5% to -25% on short prompts) and host-memory pinning fix.

#### Delivered Windows ROCm Support (`sorryhyun/anima_lora`)
- **4 Merged PRs**: **[#89](https://github.com/sorryhyun/anima_lora/pull/89)**, **[#98](https://github.com/sorryhyun/anima_lora/pull/98)**, **[#106](https://github.com/sorryhyun/anima_lora/pull/106)**, **[#114](https://github.com/sorryhyun/anima_lora/pull/114)** — Added and maintained first-class Windows ROCm support across ROCm 7.14 / 10.0 / 10.1 and PyTorch 2.13 / 2.14.

---

### Focus Areas
- **Languages & GPU:** C++, Python, HIP, Triton, AMD ROCm / Composable Kernel (WMMA, wave32, LDS layout, VGPR/register pressure, ISA inspection)
- **Workloads:** FlashAttention / SageAttention, INT8 quantization, LLM & diffusion inference, PyTorch / TorchInductor
- **Workflow:** AI-native development with coding agents, verified by A/B benchmarking, bit-exactness checks, and upstream CI

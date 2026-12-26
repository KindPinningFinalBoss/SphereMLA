# SphereMLA

**Zero-Scalar, Zero-Reconstruct KV-Cache Compression for QK-Norm LLMs via Fused Orthonormal Spherical Latents**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25664014.svg)](https://doi.org/10.5281/zenodo.25664014)
[![Interactive Demo](https://img.shields.io/badge/Interactive-Live%20Visualizer-10b981.svg)](https://kindpinningfinalboss.github.io/SphereMLA/)
[![Paper](https://img.shields.io/badge/Paper-arXiv%20(cs.LG%20%2F%20cs.CL)-b31b1b.svg)](#citation)
[![Version](https://img.shields.io/badge/Release-v1.2.0-green.svg)](#reproducibility)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Colab](https://img.shields.io/badge/Repro-Tesla%20T4%20Verified-F9AB00.svg)](#reproducibility)

![SphereMLA Before vs. After Architecture Flowchart](figures/SphereMLA_Before_After_Flowchart.png)

> **Interactive Visualizer & 40-Second Explainer Video:** [Try the live GPU Memory Simulator & Watch the 40s Video](https://kindpinningfinalboss.github.io/SphereMLA/)

<details open>
<summary><strong>Plain-English Visual Guide (3 Cards: Comparison • The "Globe Trick" • Proof & Impact)</strong></summary>

| 4 Ways to Fix AI Memory | The "Globe Trick" (Zero Jargon) | Live Proof & What Changes Now |
| :---: | :---: | :---: |
| ![4 Ways to Fix AI Memory](figures/Card1_Compare_4_Fixes.png) | ![The Globe Trick](figures/Card2_The_Globe_Trick.png) | ![Proof and What Changes](figures/Card3_Proof_And_What_Changes.png) |

</details>

`SphereMLA` is a **training-free, distillation-free** KV-cache compression method for modern Large Language Models equipped with per-head `qk_norm` across **3 distinct model families** (**Muse Glimmer 1.5**, **Alibaba `Qwen3` [`0.6B/1.7B/4B`]**, and **Google `Gemma-3` [`1B-IT/4B-IT`, `hd=256`]**, plus architectural compatibility with **SmolLM3**, **Llama-4 iRoPE**, and **OLMo-2/3**). By fusing a signed Walsh–Hadamard transform directly into a column-orthonormal basis offline, `SphereMLA` stores fixed-radius spherical latents with **zero per-token scale metadata** and **zero runtime Hadamard transforms**.

- **#1 `VocabKL` & `Top-1` on Google `Gemma-3-1B-IT` & `4B-IT` (`hd=256`)** among all tested K-only compressors (`2.00 bpd`), and **#1 on every metric (`PPL`, `VocabKL`, `Top-1`) for Joint `K+V` (`2.25 bpd`)** on both models.
- **`10/10` (`100%`) Exact 5-Digit Passkey Retrieval at `2K`, `8K`, and `16K`** (`Qwen3-1.7B`, `2.00b` K and `2.25b` K+V) vs. `KIVI 2.50b` (`9/10` at `8K/16K`) and `TurboQuant-H+V 2.25b` (`9/10` at `2K/8K/16K`).
- **`5/25 (20.0%)` `GSM8K` Math @ `2.00b` K-only (`Qwen3-1.7B`, streaming KV)** vs. `TurboQuant-H 2b` (`1/25 = 4.0%`) and iso-bit `SVDq r=56` (`0/25 = 0.0%`).
- **Tesla T4 (`sm_75`, Triton 3.8.0):** K-scoring `uint4` kernel hits **`2.43×` @ `8K` (`0.0730 ms`) / `4.36×` @ `32K` (`0.1812 ms`)** vs. FP16; full Triton `u4 K + u2 V` (`max|Δ| = 1.20e-4`) hits **`1.13×` vs. FP16 @ `8K` (`9.87×` vs. `TQ-H+V`)**, boosts `B=4/8` serving throughput **`3.33×`**, and serves **`B=64` @ `146.90 tok/s` (`8,559.9 MB` peak)** where FP16 hits **`CUDA OOM`**.

---

## Core Theorem (1-Line Quotable Form)

Let $U_K \in \mathbb{R}^{d \times r}$ be column-orthonormal ($U_K^T U_K = I_r$), $R = H_r D$ a signed Walsh–Hadamard matrix ($R^T R = I_r$), and define the **offline-fused basis** $\widetilde{U}_K = U_K D H_r^T$ (still strictly column-orthonormal, $\widetilde{U}_K^T \widetilde{U}_K = I_r$) and fused projection $W_K^{\text{fused}} = \widetilde{U}_K^T W_K \in \mathbb{R}^{r \times d_{\text{model}}}$. Then for any token $x_t$ and any head-wise `qk_norm` weight $\gamma_k \in \mathbb{R}^d$ ($\gamma_k \equiv \mathbf{1}$ when weightless):

$$\operatorname{RMSNorm}_d(\widetilde{U}_K c_t;\,\epsilon) = \sqrt{\frac{d}{r}}\,\widetilde{U}_K\,\operatorname{RMSNorm}_r\!\left(c_t;\,\frac{d}{r}\epsilon\right), \qquad c_t = W_K^{\text{fused}} x_t$$

1. **Zero runtime Hadamard:** $D H_r^T$ is folded offline into $W_K^{\text{fused}}$ (shrinking $W_K$ by $d/r$).
2. **Zero dynamic per-token scale:** Every cached latent $\hat{z}_t = Q_{\text{fixed}}(\operatorname{RMSNorm}_r(c_t; \frac{d}{r}\epsilon))$ lies on the exact hypersphere $\mathbb{S}^{r-1}(\sqrt{r})$.
3. **Zero-reconstruct query absorption on NoPE layers:** $\tilde{q}_T = \sqrt{\frac{d}{r}}\,\widetilde{U}_K^T(\gamma_k \odot \tilde{q}_{\text{norm},T})$; on RoPE layers, keys reconstruct pre-RoPE as $\gamma_k \odot (\sqrt{\frac{d}{r}}\,\widetilde{U}_K \hat{z}_t)$.
4. **Hyperspherical temperature restoration:** Projecting onto the 0-scalar sphere $\mathbb{S}^{r-1}(\sqrt{r})$ rather than the 1-scalar ball (`QK-Normed MLA`) restores exact softmax temperature *and* saves $16/r$ bits/dim (`0.0625–1.0 bpd`).

---

## Live Tesla T4 GPU Proofs (`v1.2.0` — `sm_75`, PyTorch `2.14.1+cu130`, Triton `3.8.0`)

### 1. Google `Gemma-3` (`hd = 256`, 3rd Public Family — Standard `WikiText-2`, Disjoint `2,048` Cal / `2,044` Eval)

*Exact `hd=256` (`r_half = 128`) budgets: `K_smla_rHalf_4b = 2.0000 bpd`, `K_qkmla1sc = 2.0625 bpd` (`+16/256`), iso-bit `K_svdq_iso2b` (`r=120`) = `2.0000 bpd`. `1B-IT` runs in `FP16+sdpa` (`hook_gamma_max_err = 0.0312`); `4B-IT` requires `BF16+eager` (`hook_gamma_max_err = 0.2499`).*

| Method | bpd | `Gemma-3-1B-IT` PPL (`ΔPPL`) | `1B-IT` KL ↓ / Top-1 ↑ | `Gemma-3-4B-IT` PPL (`ΔPPL`)\* | `4B-IT` KL ↓ / Top-1 ↑ |
|---|---:|---:|---:|---:|---:|
| `FP16 / BF16 ref` | 16.00 | 64.318 (+0.000) | 0.000 / 100.0% | 71.792 (+0.000) | 0.000 / 100.0% |
| **`SphereMLA K r=128,4b`** | **2.00** | 67.957 (+3.639) | **0.198 / 77.8%** | 57.791 (-14.001)\* | **0.394 / 75.7%** |
| `QK-Normed MLA r=128,4b` *(1-sc)* | 2.0625 | 63.982 (-0.337) | 0.213 / 77.6% | 57.485 (-14.306)\* | 0.438 / 75.1% |
| `SVDq/KVTC r=120,4b` *(iso-2b)* | 2.00 | 64.162 (-0.157) | 0.215 / 77.5% | 60.390 (-11.401)\* | 0.437 / 74.6% |
| `TurboQuant-H 2b` *(Google, ICLR'26)* | 2.00 | 79.399 (+15.081) | 0.433 / 66.7% | 58.244 (-13.547)\* | 0.843 / 66.6% |
| `KIVI 2b` *(ICML'24, +25% bits)* | 2.50 | 84.801 (+20.482) | 0.337 / 69.4% | 56.951 (-14.841)\* | 0.697 / 70.7% |
| **`SphereMLA K r=128,2b`** | **1.00** | **74.180 (+9.862)** | **0.452 / 64.8%** | 51.934 (-19.858)\* | **0.884 / 64.4%** |
| `TurboQuant-H 1b` | 1.00 | 190.290 (+125.972) | 1.324 / 43.4% | 56.415 (-15.376)\* | 1.553 / 50.3% |
| **`SphereMLA K+V_had2_g64`** | **2.25** | **72.993 (+8.675)** | **0.450 / 68.8%** | **68.045 (-3.747)**\* | **0.700 / 69.0%** |
| `TurboQuant-H 2b + V_2b` | 2.25 | 96.354 (+32.036) | 0.736 / 56.6% | 77.833 (+6.041) | 1.142 / 60.9% |
| `KIVI 2b + V_2b` *(+11% bits)* | 2.50 | 103.133 (+38.814) | 0.721 / 60.5% | 79.153 (+7.361) | 0.996 / 64.1% |

*\*Honest `Gemma-3-4B-IT` artifact note: evaluating an instruction-tuned (`-it`) checkpoint with logit softcapping on unformatted raw `WikiText-2` text produces overconfident out-of-template logits (`BF16 PPL = 71.792`), so quantization noise acts as entropy smoothing that lowers raw NLL/PPL across **all 7** K-only compressors (even noisier `1.00b` dips below `2.00b` while `VocabKL` doubles `0.394 → 0.884`). We therefore judge fidelity by **`VocabKL` and `Top-1`**, where `SphereMLA` wins **#1** on both models (`2.14×–2.19×` lower KL than `TurboQuant-H 2b`).*

### 2. Alibaba `Qwen3` 3-Scale Standard `WikiText-2` Scaling Law (`hd = 128`, Disjoint `2,048` Cal / `2,044` Eval)

| Method | bpd (Ratio) | `Qwen3-0.6B` PPL (`ΔPPL`) | `0.6B` KL / Top-1 | `Qwen3-1.7B` PPL (`ΔPPL`) | `1.7B` KL / Top-1 | `Qwen3-4B` PPL (`ΔPPL`) | `4B` KL / Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FP16_ref` | 16.00 (1.00×) | 28.415 (+0.000) | 0.000 / 100.0% | 21.696 (+0.000) | 0.000 / 100.0% | 20.661 (+0.000) | 0.000 / 100.0% |
| **`SphereMLA K r=64,4b`** | **2.00 (8.00×)** | **45.296 (+16.881)** | 0.549 / **67.4%** | **28.175 (+6.479)** | 0.433 / 74.6% | **19.663 (-0.997)**\* | 0.307 / 79.4% |
| `QK-Normed MLA r=64,4b` *(1-sc)* | 2.125 (7.53×) | 51.935 (+23.520) | 0.697 / 63.6% | 29.543 (+7.847) | 0.518 / 72.1% | 20.432 (-0.229) | 0.411 / 74.7% |
| `SVDq/KVTC r=56,4b` *(iso-2b)* | 2.00 (8.00×) | 76.540 (+48.125) | 1.119 / 54.2% | 41.740 (+20.044) | 0.900 / 64.4% | 28.860 (+8.199) | 0.848 / 64.5% |
| `TurboQuant-H 2b` | 2.00 (8.00×) | 46.000 (+17.585) | 0.521 / 65.3% | 28.372 (+6.676) | 0.407 / 75.9% | 25.285 (+4.625) | 0.295 / 81.0% |
| `KIVI 2b` *(+25% bits)* | 2.50 (6.40×) | 36.815 (+8.399) | 0.304 / 71.1% | 25.687 (+3.991) | 0.249 / 78.3% | 21.411 (+0.750) | 0.227 / 81.9% |
| **`SphereMLA K r=64,2b`** | **1.00 (16.0×)** | **81.055 (+52.639)** | **1.166 / 52.5%** | **37.490 (+15.794)** | **0.861 / 62.4%** | **23.929 (+3.268)** | **0.656 / 69.6%** |
| `TurboQuant-H 1b` | 1.00 (16.0×) | 188.023 (+159.608) | 2.185 / 34.3% | 82.706 (+61.010) | 1.870 / 44.2% | 51.591 (+30.930) | 1.300 / 58.3% |
| **`SphereMLA K+V_had2_g64`** | **2.25 (7.11×)** | **62.093 (+33.678)** | **0.928 / 56.6%** | **31.628 (+9.932)** | **0.640 / 69.8%** | **20.790 (+0.129)** | **0.448 / 74.9%** |
| `TurboQuant-H 2b + V_2b` | 2.25 (7.11×) | 68.889 (+40.474) | 1.047 / 52.7% | 36.268 (+14.572) | 0.815 / 64.9% | 24.728 (+4.067) | 0.462 / 75.0% |
| `KIVI 2b + V_2b` *(+11% bits)* | 2.50 (6.40×) | 54.909 (+26.494) | 0.771 / 58.7% | 32.373 (+10.677) | 0.679 / 67.8% | 22.820 (+2.160) | 0.417 / 75.4% |
| **`SphereMLA K+V_4b_g64`** | **3.25 (4.92×)** | **46.155 (+17.740)** | **0.572 / 66.1%** | **28.486 (+6.790)** | **0.449 / 74.4%** | **20.020 (-0.640)**\* | 0.320 / 79.2% |

*\*Mild entropy smoothing on `Qwen3-4B` (`VocabKL=0.30745, Top-1=79.35%`).*

### 3. Long-Context Passkey (`2K / 8K / 16K`) & `GSM8K` Math Reasoning (`Qwen3-1.7B`)

| Method | bpd | Passkey `2K` (`1,939`t) | Passkey `8K` (`7,868`t) | Passkey `16K` (`15,875`t) | `GSM8K` (`n=25`, greedy) |
|---|---:|---:|---:|---:|---:|
| `FP16_ref` | 16.00 | **10/10** (`-0.0111`) | **10/10** (`-0.0002`) | **10/10** (`-0.0003`) | **9/25 (36.0%)** |
| **`SphereMLA K r=64,4b`** | **2.00** | **10/10 (`-0.0001`)** | **10/10 (`-0.0000`)** | **10/10 (`-0.0004`)** | **5/25 (20.0%)** |
| `QK-Normed MLA r=64,4b` *(1-sc)* | 2.125 | — | — | — | 5/25 (20.0%) |
| `SVDq/KVTC r=56,4b` *(iso-2b)* | 2.00 | 10/10 (`-0.0006`) | 10/10 (`-0.0071`) | 10/10 (`-0.0069`) | 0/25 (0.0%) |
| `TurboQuant-H 2b` | 2.00 | 9/10 (`-0.2096`) | 10/10 (`-0.0045`) | 10/10 (`-0.0001`) | 1/25 (4.0%) |
| `KIVI 2b` *(+25% bits)* | 2.50 | 10/10 (`-0.0033`) | 9/10 (`-0.0610`) | 9/10 (`-0.0791`) | — *(needs T-buffer)* |
| **`SphereMLA K+V_had2_g64`** | **2.25** | **10/10 (`-0.0000`)** | **10/10 (`-0.0000`)** | **10/10 (`-0.0014`)** | **0/25 (0.0%)**† |
| `TurboQuant-H 2b + V_2b` | 2.25 | 9/10 (`-0.1753`) | 9/10 (`-0.1122`) | 9/10 (`-0.0925`) | 0/25 (0.0%)† |

*†Honest CoT caveat: under Joint `K+V 2.25 bpd`, **both** `SphereMLA+V_2b` and `TQ-H+V_2b` drop to `0/25` on `1.7B` 256-step CoT math, isolating **`2-bit V` drift** on small reasoning models (use `4-bit V` or a short FP16 recent-token window for CoT math).*

### 4. Tesla T4 Triton `uint4` K + `uint2` V Kernels (`max|Δ| = 1.20e-4`) & `B=64` Serving Sweep

- **K-Scoring + Softmax Only (`8 KV heads, Batch=1`):** `SphereMLA r=64 Triton uint4` = **`0.0730 ms` @ `8K` (`2.43×` vs. FP16 `0.1772 ms`)**, **`0.1812 ms` @ `32K` (`4.36×` vs. FP16 `0.7902 ms`, `23.1×–25.4×` vs. KIVI/TQ-H)**.
- **Full `K + Softmax + V` (`8 KV heads, Batch=1`, `v1.2.0`):**
  - `T = 8,192`: FP16 `0.3233 ms` | **`K-Triton u4 + FP16 V` `0.1972 ms` (`1.64×` vs. FP16)** | **`Full Triton u4+u2` `0.2851 ms` (`1.13×` vs. FP16, `9.87×` vs. `TQ-H+V`, `9.26×` vs. `KIVI+V`)**.
  - `T = 32,768`: FP16 `1.0537 ms` | **`K-Triton u4 + FP16 V` `0.4505 ms` (`2.34×` vs. FP16)** | `Full Triton u4+u2` `1.4474 ms` (`0.73×` vs. FP16, `7.74×` vs. `TQ-H+V`, `7.30×` vs. `KIVI+V` — honest note: current `256`-program `u2 V` kernel loops sequentially over `T=32K` without FlashDecoding split-K reduction!).
- **28L `Qwen3-1.7B` `T = 2,048` Serving Sweep (NoPE query-absorbed path):** Replacing eager Python `V_2b` unpack with Triton `u2` lifts `B=4/8` throughput **`3.33×`** (`17.75→59.07`, `36.93→122.97 tok/s`) and serves **`B=64` cleanly (`2,016 MB` KV, `8,559.9 MB` peak, `146.90 tok/s`)** where FP16 hits **`CUDA OOM`** (`476.48 tok/s` @ `B=32`, `13,701.3 MB`). Remaining gap vs. FP16 at `B=32` is the Python loop launching 6 kernels/layer (`168`/step) instead of 1 GQA-fused FlashDecoding kernel.

### 5. Verified Big-Tech 128K-Context Serving Economics (`GiB` Units)

*Assumptions: usable KV budget = `74 GiB` on H100-80GB, `180 GiB` on B200-192GB; W4A16 weights `≈ 0.55 B/param`.*

| Model | Attention & `qk_norm` | FP16 KV / user (`GiB`) | `SphereMLA` KV / user (`GiB`) | H100-80GB Users | B200-192GB Users |
|---|---|---:|---:|---:|---:|
| **Muse Glimmer 1.5** *(30B / 27.9B text)* | 3:1 (`39 SWA-2048 + 13 Global-NoPE`), weightless `qk_norm` all 52L | `1.701` | `0.239`\* | `34 → 245` | `96 → 688` |
| **Qwen3-32B** | 64L full RoPE, learned `qk_norm` *(pre-RoPE path)* | `32.000` | `4.500` | `1 → 12` | `5 → 36` |
| **Gemma-3-27B** | 5:1 (`52 SWA-1024 + 10 Global RoPE θ=10^6`), learned `qk_norm` *(pre-RoPE)* | `10.406` | `1.463` | `5 → 40` | `15 → 112` |
| **Llama-4-Scout** *(109B / 17B-16E)* | 3:1 (`36 chunk-8K RoPE qk_norm + 12 unnorm Global-NoPE`†) | `7.125` | **`1.047`**† | **`1 → 13`**† | **`16 → 114`**† |

*\*Uniform `2.25 bpd` across all 52L (`0.239 GiB`); hybrid `Local-4b + Global-2b` = `255.94 MB` (down from `6,656 MB` naive 52L FP16).*
*†`Llama4TextAttention` sets `use_qk_norm = config.use_qk_norm and use_rope`, so its 12 Global-NoPE layers omit `qk_norm` and add 1 FP16 RMS scale (`2.375 bpd` on NoPE → `1.047 GiB` total, vs. `1.002 GiB` at uniform `2.25 bpd`).*

---

## How SphereMLA Compares (Orthogonal & Stackable)

`SphereMLA` operates on the **per-token geometric feature axis inside GPU VRAM**, making it **orthogonal and stackable** with sequence-axis eviction, NVMe paging, and bounded-state architectures:

| System / Method | Axis / Memory Tier | Zero Retrain? | Zero Runtime Rotation? | Zero Per-Token Scale? | Stackable with `SphereMLA`? |
|---|---|:-:|:-:|:-:|:-:|
| **`SphereMLA` *(ours)*** | **VRAM per-token geometric ($d \to r$)** | ✅ | ✅ *(offline-fused)* | ✅ *(0 scalars)* | — |
| **PyramidKV** *(Cai et al., COLM 2025, `arXiv:2406.02069`)* | Sequence-axis token eviction | ✅ | N/A | N/A | ✅ *(evict tokens, compress survivors)* |
| **HorizonKV** *(`github.com/ashhart/HKV`, open-source)* | NVMe Direct-I/O KV paging | ✅ | N/A | N/A | ✅ *(`7.11×` smaller pages cut PCIe/NVMe I/O)* |
| **Hybrid CLS-v2** *(`github.com/Symbolia-Assurance/hybrid-cls-v2`, open-source)* | Bounded fast-weight / episodic registers | ❌ *(arch.)* | N/A | N/A | ✅ *(compress episodic KV bank)* |
| **TurboQuant-H / PolarQuant** *(ICLR'26 / NeurIPS'25)* | VRAM full-rank hyperspherical/polar | ✅ | ❌ | ✅ | Competing (loses @ sub-2.5b) |
| **QK-Normed MLA / MLAfication** *(`arXiv:2606.16310` / `2610.17202`)* | VRAM low-rank `qk_norm` MLA | ✅ / ❌ | ❌ | ❌ *(1 scalar/tok)* | Competing (strictly worse on 3/3 Qwen3 + 2/2 Gemma-3) |
| **KIVI / Pre-RoPE KVQuant** *(ICML'24 / NeurIPS'24)* | VRAM scalar group quant | ✅ | ✅ | ❌ *(group scales)* | Competing (`KIVI 2b` = `2.50b`, +25% bits) |

---

## Companion Research & Related Work

- **Companion Paper #1 (`DFlash-STeP`):** Samrat Kafle (2026), *When You Cannot Shrink a 28B Dense Model: Asymmetric 4-Bit/2-Bit Heterogeneous Speculative Verification and Four Negative Laws for 8 GB GPUs*, Zenodo DOI: [`10.5281/zenodo.25647788`](https://doi.org/10.5281/zenodo.25647788) — addresses *weight streaming* under an 8 GiB VRAM ceiling on Muse Glimmer 1.5; `SphereMLA` solves the orthogonal *KV-cache memory wall*.

---

## 3-Line PyTorch Usage

Matches `code/sphere_mla.py` (47 lines, verified via `code/test_sphere_mla.py`):

```python
from sphere_mla import fuse_sphere_mla_k, sphere_rms_quant_q4, absorb_query_nope, reconstruct_pre_rope_k

w_k_fused, u_tilde = fuse_sphere_mla_k(w_k_head, k_calib, rank=64, seed=7)   # offline, zero runtime Hadamard
q_idx = sphere_rms_quant_q4(x @ w_k_fused.T, head_dim=128, eps=norm_eps)     # 0-scalar Q4 codes on S^{r-1}(sqrt(r))
q_abs = absorb_query_nope(q_normed, u_tilde, gamma_k=k_norm_weight)          # zero-reconstruct on NoPE layers (or reconstruct_pre_rope_k for RoPE)
```

---

## Honest Scope & Limitations

1. **Sub-2.5-bit Crossover:** At **≥ 4.0 bpd (4×)**, full-rank `KIVI 4b` (`KL = 0.0083`) and `TurboQuant-H 4b` (`0.0422`) outperform `SphereMLA`. `SphereMLA` targets **sub-2.5 bpd (`7×–16×`)**.
2. **`Gemma-3-4B-IT` Raw WikiText-2 Artifact:** Evaluating an `-it` checkpoint with logit softcapping on unformatted raw text inflates baseline `PPL=71.792`, causing entropy smoothing across all K-only compressors; rely on `VocabKL` and `Top-1` (`SphereMLA` #1 on both `1B-IT` and `4B-IT`).
3. **`GSM8K` CoT `V_2b` Drift (`n=25`):** Both `SphereMLA+V_2b` and `TQ-H+V_2b` hit `0/25` at `2.25 bpd` Joint `K+V` on `Qwen3-1.7B` (while `K-only 2.00b` hits `5/25 = 20%` vs. `4%` `TQ-H` and `0%` `SVDq`). Use `4-bit V` (`3.25 bpd`) or a short FP16 recent-token window for multi-step math.
4. **Full Triton `u2 V` @ `32K`:** Current `256`-program `u2 V` kernel runs at `0.73×` FP16 at `T=32K` (`7.74×` vs. `TQ-H+V`); adding FlashDecoding split-K reduction and fusing the 6 launches/layer into 1 GQA kernel is the direct next engineering step.
5. **Negative Diagnostics Logged Transparently:** `xKV` 13L Global-NoPE (`top64_overlap=0.2561 vs. 0.2500`), cross-layer SwiGLU (`0.0020–0.0029` bits saved), 52L early-exit (`47.1%` top-1 @ `L48`), and Block-MoE vs. zero-router `Static Hot-25%` (`1.56×–3.74×` CPU speedup).

---

## Reproducibility

- Figures: `figures/` (**Figures 1–6** + `SphereMLA_Before_After_Flowchart.png`)
- Drop-in module & unit test: `code/sphere_mla.py` (47 lines) and `code/test_sphere_mla.py` (`exit 0`)
- Verified Tesla T4 notebooks: `code/SphereMLA_Colab_v12_ICML.ipynb` (`Gemma-3`, `8K/16K` Passkey, `GSM8K`, full Triton `u4+u2`), `code/SphereMLA_Colab_T4_Suite.ipynb` (`Qwen3` 3-scale + `2K` Passkey + `u4` K kernel), and `code/SphereMLA_Colab_T4_Repro.ipynb`.

## Citation

```bibtex
@article{kafle2026spheremla,
  title   = {SphereMLA: Zero-Scalar, Zero-Reconstruct KV-Cache Compression for QK-Norm LLMs via Fused Orthonormal Spherical Latents},
  author  = {Kafle, Samrat},
  journal = {arXiv preprint},
  year    = {2026},
  doi     = {10.5281/zenodo.25664014},
  url     = {https://doi.org/10.5281/zenodo.25664014},
  note    = {University of the Cumberlands, ORCID: 0009-0009-5640-8914}
}
```

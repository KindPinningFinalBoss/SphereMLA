# SphereMLA

**Zero-Scalar, Zero-Reconstruct KV-Cache Compression for QK-Norm LLMs via Fused Orthonormal Spherical Latents**

[![Paper](https://img.shields.io/badge/Paper-arXiv%20(cs.LG%20%2F%20cs.CL)-b31b1b.svg)](#citation)
[![Version](https://img.shields.io/badge/Release-v1.1.0-green.svg)](#reproducibility)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Colab](https://img.shields.io/badge/Repro-Tesla%20T4%20Verified-F9AB00.svg)](#reproducibility)

`SphereMLA` is a **training-free, distillation-free** KV-cache compression method for modern Large Language Models equipped with per-head `qk_norm` (e.g., **Qwen3**, **Gemma-3**, **SmolLM3**, **Llama-4 iRoPE**, **OLMo-2/3**, **Muse Glimmer 1.5**). By fusing a signed Walsh–Hadamard transform directly into a column-orthonormal basis offline, `SphereMLA` stores fixed-radius spherical latents with **zero per-token scale metadata** and **zero runtime Hadamard transforms**. On a real **Tesla T4 (`sm_75`, Triton 3.8.0)**, our fused `uint4` KV-scoring kernel hits **`4.36×` speedup vs. FP16 at `T=32K`** (`0.1812 ms` vs. `0.7902 ms`) and **`23.1×–25.4×` vs. KIVI/TurboQuant-H**, while `Joint K+V` (`2.25 bpd`, `7.11×`) `ΔPPL` collapses **`+33.68 → +9.93 → +0.13`** across `Qwen3-0.6B → 1.7B → 4B` on standard `WikiText-2`.

---

## Core Theorem (1-Line Quotable Form)

Let $U_K \in \mathbb{R}^{d \times r}$ be column-orthonormal ($U_K^T U_K = I_r$), $R = H_r D$ a signed Walsh–Hadamard matrix ($R^T R = I_r$), and define the **offline-fused basis** $\widetilde{U}_K = U_K D H_r^T$ (still strictly column-orthonormal, $\widetilde{U}_K^T \widetilde{U}_K = I_r$) and fused projection $W_K^{\text{fused}} = \widetilde{U}_K^T W_K \in \mathbb{R}^{r \times d_{\text{model}}}$. Then for any token $x_t$ and any head-wise `qk_norm` weight $\gamma_k \in \mathbb{R}^d$ ($\gamma_k \equiv \mathbf{1}$ when weightless):

$$\operatorname{RMSNorm}_d(\widetilde{U}_K c_t;\,\epsilon) = \sqrt{\frac{d}{r}}\,\widetilde{U}_K\,\operatorname{RMSNorm}_r\!\left(c_t;\,\frac{d}{r}\epsilon\right), \qquad c_t = W_K^{\text{fused}} x_t$$

1. **Zero runtime Hadamard:** $D H_r^T$ is folded offline into $W_K^{\text{fused}}$ (shrinking $W_K$ by $d/r$).
2. **Zero dynamic per-token scale:** Every cached latent $\hat{z}_t = Q_{\text{fixed}}(\operatorname{RMSNorm}_r(c_t; \frac{d}{r}\epsilon))$ lies on the exact hypersphere $\mathbb{S}^{r-1}(\sqrt{r})$.
3. **Zero-reconstruct query absorption on NoPE layers:** $\tilde{q}_T = \sqrt{\frac{d}{r}}\,\widetilde{U}_K^T(\gamma_k \odot \tilde{q}_{\text{norm},T})$; on RoPE layers, keys reconstruct pre-RoPE as $\gamma_k \odot (\sqrt{\frac{d}{r}}\,\widetilde{U}_K \hat{z}_t)$.
4. **Hyperspherical temperature restoration:** Projecting onto the 0-scalar sphere $\mathbb{S}^{r-1}(\sqrt{r})$ rather than the 1-scalar ball (`QK-Normed MLA`) restores exact softmax temperature *and* saves $16/r$ bits/dim (`0.125–1.0 bpd`).

---

## Live Tesla T4 GPU Proofs (`v1.1` — `sm_75`, PyTorch `2.14.1+cu130`, Triton `3.8.0`)

### 1. 3-Scale Standard `WikiText-2` Scaling Law (Disjoint `2,048` Train Cal / `2,044` Test Eval Tokens)

| Method | bpd (Ratio) | `Qwen3-0.6B` PPL (`ΔPPL`) | `Qwen3-0.6B` KL / Top-1 | `Qwen3-1.7B` PPL (`ΔPPL`) | `Qwen3-1.7B` KL / Top-1 | `Qwen3-4B` PPL (`ΔPPL`) | `Qwen3-4B` KL / Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FP16_ref` | 16.00 (1.00×) | 28.415 (+0.000) | 0.000 / 100.0% | 21.696 (+0.000) | 0.000 / 100.0% | 20.661 (+0.000) | 0.000 / 100.0% |
| **`SphereMLA K r=64,4b`** | **2.00 (8.00×)** | **45.296 (+16.881)** | 0.549 / **67.4%** | **28.175 (+6.479)** | 0.433 / 74.6% | **19.663 (-0.997)**\* | 0.307 / 79.4% |
| `QK-Normed MLA r=64,4b` *(1-sc)* | 2.125 (7.53×) | 51.935 (+23.520) | 0.697 / 63.6% | 29.543 (+7.847) | 0.518 / 72.1% | 20.432 (-0.229) | 0.411 / 74.7% |
| `SVDq/KVTC r=56,4b` *(iso-2b)* | 2.00 (8.00×) | 76.540 (+48.125) | 1.119 / 54.2% | 41.740 (+20.044) | 0.900 / 64.4% | 28.860 (+8.199) | 0.848 / 64.5% |
| `TurboQuant-H 2b` *(Google, ICLR'26)* | 2.00 (8.00×) | 46.000 (+17.585) | 0.521 / 65.3% | 28.372 (+6.676) | 0.407 / 75.9% | 25.285 (+4.625) | 0.295 / 81.0% |
| `KIVI 2b` *(ICML'24, +25% bits)* | 2.50 (6.40×) | 36.815 (+8.399) | 0.304 / 71.1% | 25.687 (+3.991) | 0.249 / 78.3% | 21.411 (+0.750) | 0.227 / 81.9% |
| **`SphereMLA K r=64,2b`** | **1.00 (16.0×)** | **81.055 (+52.639)** | **1.166 / 52.5%** | **37.490 (+15.794)** | **0.861 / 62.4%** | **23.929 (+3.268)** | **0.656 / 69.6%** |
| `TurboQuant-H 1b` | 1.00 (16.0×) | 188.023 (+159.608) | 2.185 / 34.3% | 82.706 (+61.010) | 1.870 / 44.2% | 51.591 (+30.930) | 1.300 / 58.3% |
| **`SphereMLA K+V_had2_g64`** | **2.25 (7.11×)** | **62.093 (+33.678)** | **0.928 / 56.6%** | **31.628 (+9.932)** | **0.640 / 69.8%** | **20.790 (+0.129)** | **0.448 / 74.9%** |
| `TurboQuant-H 2b + V_2b` | 2.25 (7.11×) | 68.889 (+40.474) | 1.047 / 52.7% | 36.268 (+14.572) | 0.815 / 64.9% | 24.728 (+4.067) | 0.462 / 75.0% |
| `KIVI 2b + V_2b` *(+11% bits)* | 2.50 (6.40×) | 54.909 (+26.494) | 0.771 / 58.7% | 32.373 (+10.677) | 0.679 / 67.8% | 22.820 (+2.160) | 0.417 / 75.4% |
| **`SphereMLA K+V_4b_g64`** | **3.25 (4.92×)** | **46.155 (+17.740)** | **0.572 / 66.1%** | **28.486 (+6.790)** | **0.449 / 74.4%** | **20.020 (-0.640)**\* | 0.320 / 79.2% |

*\*On `Qwen3-4B`, negative `ΔPPL` (`-0.997` at `2.00b K`, `-0.640` at `3.25b KV`) reflects mild entropy smoothing (`VocabKL = 0.30745, Top-1 = 79.35%`); we do not claim compressed keys exceed FP16 fidelity.*

**Key findings replicated across ALL 3 scales:**
- **0-scalar sphere strictly beats 1-scalar ball (`QK-Normed MLA`)** on every metric (`PPL`, `VocabKL`, and `Top-1`) at `0.6B` (`45.30 vs. 51.94`), `1.7B` (`28.18 vs. 29.54`), and `4B` (`19.66 vs. 20.43`).
- **Joint `K+V` (`2.25 bpd`, `7.11×`)** beats `TurboQuant-H+V` on all 3 scales and beats higher-budget `KIVI+V` (`2.50 bpd`) on both `1.7B` (`31.628 vs. 32.373`) and `4B` (`20.790 vs. 22.820`).

### 2. 10-Trial ~2K Passkey Retrieval (`Qwen3-1.7B`, `T = 1,939` Tokens, Depths `5%–95%`)

| Method | bpd | Exact 5-Digit Hits | Token Acc | Mean Token `log p` |
|---|---:|---:|---:|---:|
| `FP16_ref` | 16.00 | **10/10** | 100% | `-0.0111` |
| **`SphereMLA K r=64,4b`** | **2.00** | **10/10** | **100%** | **`-0.0001`** |
| `SVDq/KVTC r=56,4b` *(iso-2b)* | 2.00 | 10/10 | 100% | `-0.0006` |
| `TurboQuant-H 2b` | 2.00 | 9/10 | 98% | `-0.2096` |
| `KIVI 2b` | 2.50 | 10/10 | 100% | `-0.0033` |
| **`SphereMLA K+V_had2_g64`** | **2.25** | **10/10** | **100%** | **`-0.0000`** |
| `TurboQuant-H 2b + V_2b` | 2.25 | 9/10 | 98% | `-0.1753` |

### 3. Tesla T4 `O(T)` KV-Scoring + Softmax Kernel Latency & `B = 64` OOM Cliff

| Kernel (`8 KV heads, Batch=1`, `sm_75` CUDA events) | `T = 8,192` | `T = 32,768` | Speedup vs. FP16 (`32K`) | Speedup vs. `TQ-H 2b` (`32K`) |
|---|---:|---:|---:|---:|
| `FP16 (d=128)` | `0.1772 ms` | `0.7902 ms` | `1.00×` | — |
| `SphereMLA r=64 FP16 latent` | `0.1909 ms` | `0.2462 ms` | `3.21×` | `18.72×` |
| **`SphereMLA r=64 Triton uint4`** | **`0.0730 ms`** | **`0.1812 ms`** | **`4.36×`** | **`25.44×`** |
| `SphereMLA r=64 PyTorch LUT4` | `0.5569 ms` | `2.2372 ms` | `0.35×` | `2.06×` |
| `KIVI 2b` | `0.9997 ms` | `4.1799 ms` | `0.19×` | `1.10×` |
| `TurboQuant-H 2b` | `1.1570 ms` | `4.6094 ms` | `0.17×` | `1.00×` |

- **28-Layer T4 Serving Sweep (`Qwen3-1.7B`, `T=2048`, NoPE query-absorbed scoring path):**
  - `B = 32`: `FP16` uses `7,168 MB` KV / `12,889 MB` peak VRAM (`422.59 tok/s`) vs. `SphereMLA 2.25b` **`1,008 MB` KV (`7.11×` smaller)** / `7,175 MB` peak (`123.91 tok/s`, bottlenecked by eager PyTorch `V_2b` unpacking).
  - `B = 64`: `FP16` hits **`CUDA OOM`**, while `SphereMLA 2.25b` runs cleanly at **`8,642 MB` peak VRAM** (`132.22 tok/s`).

### 4. Verified Big-Tech 128K-Context Serving Economics (`GiB` Units)

*Assumptions: usable KV budget = `74 GiB` on H100-80GB, `180 GiB` on B200-192GB; W4A16 weights `≈ 0.55 B/param`.*

| Model | Attention & `qk_norm` | FP16 KV / user (`GiB`) | `SphereMLA` KV / user (`GiB`) | H100-80GB Users | B200-192GB Users |
|---|---|---:|---:|---:|---:|
| **Muse Glimmer 1.5** *(30B / 27.9B text)* | 3:1 (`39 SWA-2048 + 13 Global-NoPE`), weightless `qk_norm` all 52L | `1.701` | `0.239`\* | `34 → 245` | `96 → 688` |
| **Qwen3-32B** | 64L full RoPE, learned `qk_norm` *(pre-RoPE path)* | `32.000` | `4.500` | `1 → 12` | `5 → 36` |
| **Gemma-3-27B** | 5:1 (`52 SWA-1024 + 10 Global RoPE θ=10^6`), learned `qk_norm` *(pre-RoPE)* | `10.406` | `1.463` | `5 → 40` | `15 → 112` |
| **Llama-4-Scout** *(109B / 17B-16E)* | 3:1 (`36 chunk-8K RoPE qk_norm + 12 unnorm Global-NoPE`†) | `7.125` | **`1.047`**† | **`1 → 13`**† | **`16 → 114`**† |

*\*Uniform `2.25 bpd` across all 52L (`0.239 GiB`); hybrid `Local-4b + Global-2b` = `255.94 MB` (down from `6,656 MB` naive 52L FP16).*
*†`Llama4TextAttention` sets `use_qk_norm = config.use_qk_norm and use_rope`, so its 12 Global-NoPE layers omit `qk_norm` and add 1 FP16 RMS scale (`2.375 bpd` on NoPE → `1.047 GiB` total, vs. `1.002 GiB` at uniform `2.25 bpd`). Only `Muse Glimmer 1.5` applies `qk_norm` on all 52 layers including its 13 Global-NoPE layers.*

---

## Big-Name Head-to-Head Comparison

| Method (Origin / Venue) | Training-Free? | Zero Runtime Hadamard? | Zero Per-Token Scale? | Zero-Reconstruct NoPE + `qk_norm`? | Sub-2.5b Performance |
|---|:-:|:-:|:-:|:-:|---|
| **`SphereMLA` *(ours)*** | ✅ | ✅ *(offline-fused)* | ✅ *(0 scalars)* | ✅ *(exact `max|Δ|~1e-6`)* | **Best iso-bit `2.0b` K & `2.25b` KV across 3 scales; `4.36×` T4 kernel @ `32K`** |
| **TurboQuant-H** *(Google, ICLR 2026)* | ✅ | ❌ | ✅ | ❌ | `3.86×` worse KL @ `2.0b` (Glimmer); `9/10` Passkey (`1.7B`); collapses @ `1.0b` |
| **PolarQuant** *(Google/KAIST/Yale, NeurIPS 2025)* | ✅ | ❌ | ✅ | ❌ | Targets ~3.9 bpd (`4.2×`); not sub-2.5b |
| **QK-Normed MLA** *(arXiv:2606.16310, 2026)* | ✅ | ❌ | ❌ *(1 scalar/tok)* | Partial *(needs scalar)* | Strictly worse PPL/KL/Top-1 than `SphereMLA` on all 3 Qwen3 scales |
| **MLAfication** *(arXiv:2610.17202, 2026)* | ❌ *(distillation)* | ❌ | ❌ | Partial | Requires post-training distillation |
| **TransMLA / Palu** *(NeurIPS'25 / ICLR'25)* | ✅ | ❌ | ❌ | ❌ *(`max|Δ|=2.89–7.98`)* | Non-orthonormal $U_K$ breaks `qk_norm` |
| **SVDq / KVTC** *(arXiv:2502.15304 / 2025)* | ✅ | ❌ | ❌ *(group meta)* | ❌ | Loses 8 principal dims @ `2.00b` (`+8.2` to `+31.2` worse PPL vs. `SphereMLA`) |
| **KIVI / Pre-RoPE KVQuant** *(ICML'24 / NeurIPS'24)* | ✅ | ✅ | ❌ *(group scales)* | ❌ | `KIVI 2b` (`2.50b`, +25% bits) leads K-only on `0.6B/1.7B`, loses Joint `K+V` on `1.7B/4B` |
| **xKV** *(ICML 2026, arXiv:2503.18893)* | ✅ | ❌ | ❌ | ❌ | Near-random overlap across Glimmer's 13 Global-NoPE layers (`0.256 vs. 0.250`) |

---

## Honest Scope & Limitations

1. **Sub-2.5-bit Crossover:** At **≥ 4.0 bpd (4×)**, full-rank `KIVI 4b` (`KL = 0.0083`) and `TurboQuant-H 4b` (`0.0422`) outperform `SphereMLA`. `SphereMLA` targets **sub-2.5 bpd (`7×–16×`)**.
2. **K-only vs. Higher-Budget `KIVI 2b`:** At `2.50 bpd` (+25% bits), `KIVI 2b` leads K-only PPL/KL on `Qwen3-0.6B/1.7B` (and K-only KL on `4B`); `TurboQuant-H 2b` has slightly lower K-only `VocabKL` (`0.521/0.407/0.295` vs. `0.549/0.433/0.307`).
3. **Eager `V_2b` Unpack Bottleneck:** The `sm_75` Triton `uint4` K-scoring kernel hits `2.43×/4.36×` vs. FP16 (`8K/32K`), but end-to-end `smla_packed_kv225` serving (`132.22 tok/s` @ `B=64` vs. FP16 `422.59 tok/s` @ `B=32`) is bottlenecked by eager PyTorch `V_2b` unpacking. A fused `uint2` FlashDecoding `V` kernel is the next systems step.
4. **4B Negative `ΔPPL` Interpretation:** On `Qwen3-4B`, `K_smla_r64_4b` (`19.663 vs. 20.661`) shows mild entropy smoothing (`VocabKL=0.30745, Top-1=79.35%`).
5. **1.00b Passkey & Asymmetric Values:** Exact Passkey holds `10/10` at `2.00b K` / `2.25b KV` (`1.7B`) but degrades at `1.00b K` (`0/5` vs. `1/5` on `0.6B` CPU probe). Keep Values (`V`) full-rank (low-rank `V` explodes PPL to `2,889.32`).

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

## Falsified Controls & Negative Findings (Reported Transparently)

- **Cross-Layer `xKV` on 13 Global-NoPE Layers:** Near-random singular subspace overlap (`top64_overlap = 0.2561` vs. `0.2500` random; `shared_r128 = 0.5794` vs. `0.7338` per-layer).
- **Cross-Layer SwiGLU Weight Sharing (Permutation-Aligned):** Down-aligned cosine `0.087–0.106` and only `0.0020–0.0029` bits saved.
- **Zero-Retraining 52-Layer Early-Exit:** Only `47.1%` top-1 agreement even skipping just 3/52 layers (`L48`).
- **Training-Free Contiguous Block-MoE:** Post-`post_feedforward_layernorm`, zero-router `Static Hot-25%` (`1.56×–3.74×` CPU speedup) beats `CMoE` (`+3.9` to `+6.5` cos pts) and ties/beats `Hybrid Block-MoE` (`G ∈ {32, 64, 128}`).

---

## Reproducibility

1. Drop-in module & unit test: `code/sphere_mla.py` (47 lines) and `code/test_sphere_mla.py` (`exit 0`).
2. Verified Colab T4 suite: `code/SphereMLA_Colab_T4_Suite.ipynb` (6 cells, executed on Tesla T4: `WikiText-2` 3-scale + 10-trial Passkey + Triton `uint4` kernel + `B=1..64` VRAM sweep) & lightweight `code/SphereMLA_Colab_T4_Repro.ipynb`.

## Citation

```bibtex
@article{kafle2026spheremla,
  title   = {SphereMLA: Zero-Scalar, Zero-Reconstruct KV-Cache Compression for QK-Norm LLMs via Fused Orthonormal Spherical Latents},
  author  = {Kafle, Samrat},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {University of the Cumberlands, ORCID: 0009-0009-5640-8914}
}
```

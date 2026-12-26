#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF figures (+ PNG previews) for SphereMLA.

Reads strictly from:
  - exp_b_kv_results.json
  - exp_c_spherical_mla_results.json
  - exp_d1_glimmer_fused_e2e.json
  - exp_d2_qwen3_e2e.json

Zero hardcoded experimental numbers; outputs PDF + PNG into this directory.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
EXP_DIR = OUT_DIR.parent.parent / "exp_kv_think"

# Clean, colorblind-safe Okabe-Ito inspired palette
C_SMLA = "#0072B2"      # Deep blue (SphereMLA)
C_SMLA_LT = "#56B4E9"   # Sky blue (SphereMLA variants)
C_QKM = "#009E73"       # Teal (QK-Normed MLA 1-scalar)
C_SVDQ = "#CC79A7"      # Muted magenta (SVDq / KVTC)
C_TQ = "#D55E00"        # Vermilion (TurboQuant-H)
C_KIVI = "#E69F00"      # Amber (KIVI)
C_KVQ = "#7F7F7F"       # Gray (KVQuant / baseline)
C_DARK = "#222222"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_jsons():
    b = json.loads((EXP_DIR / "exp_b_kv_results.json").read_text(encoding="utf-8"))
    c = json.loads((EXP_DIR / "exp_c_spherical_mla_results.json").read_text(encoding="utf-8"))
    d1 = json.loads((EXP_DIR / "exp_d1_glimmer_fused_e2e.json").read_text(encoding="utf-8"))
    d2 = json.loads((EXP_DIR / "exp_d2_qwen3_e2e.json").read_text(encoding="utf-8"))
    return b, c, d1, d2


def mean_global_scheme(c_data: dict, key: str) -> tuple[float, float, float]:
    g = [L for L in c_data["layer_evaluations"] if L["type"] == "global_nope"]
    bpd = g[0]["schemes"][key]["eff_bpd"]
    kl = float(np.mean([L["schemes"][key]["attn_kl_div"] for L in g]))
    t1 = float(np.mean([L["schemes"][key]["top1_match"] for L in g]))
    return bpd, kl, t1


def make_fig1(c_data: dict):
    """Fig 1: Offline-fused SphereMLA architecture diagram + sub-2.5b crossover curve."""
    fig = plt.figure(figsize=(10.2, 3.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.22)

    # --- Panel A: Clean Architecture Diagram ---
    ax0 = fig.add_subplot(gs[0])
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 6.2)
    ax0.axis("off")
    ax0.set_title("(a) Offline-Fused SphereMLA (Zero Runtime Hadamard)", loc="left", pad=8)

    def box(x, y, w, h, text, fc="#F0F5FA", ec=C_SMLA, lw=1.3, fs=7.6, weight="normal"):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax0.add_patch(p)
        ax0.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                 fontsize=fs, fontweight=weight, color=C_DARK)

    def arrow(x1, y1, x2, y2, color=C_DARK):
        ax0.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=11))

    # Offline strip
    bg_off = mpatches.FancyBboxPatch(
        (0.15, 3.95), 9.7, 1.95, boxstyle="round,pad=0.05,rounding_size=0.15",
        facecolor="#F7F9FC", edgecolor="#BCC8D6", linewidth=0.9, linestyle="--",
    )
    ax0.add_patch(bg_off)
    ax0.text(0.35, 5.62, "OFFLINE (once per model, zero retraining)", fontsize=7.0,
             fontweight="bold", color="#4A5A6A")
    box(0.35, 4.25, 2.3, 1.05, "Calibrate SVD\n$U_K \\in \\mathbb{R}^{d \\times r}$\n($U_K^\\top U_K = I_r$)", fc="#E8F1FA", ec=C_SMLA)
    arrow(2.75, 4.78, 3.25, 4.78)
    box(3.3, 4.25, 2.75, 1.05, "Fuse Signed Hadamard\n$\\widetilde{U}_K = U_K D H_r^\\top$\n(still orthonormal!)", fc="#E8F1FA", ec=C_SMLA)
    arrow(6.15, 4.78, 6.65, 4.78)
    box(6.7, 4.25, 2.95, 1.05, "Weight Fusion\n$W_K^{\\mathrm{fused}} = \\widetilde{U}_K^\\top W_K$\n($d/r\\times$ smaller)", fc="#D6E9FA", ec=C_SMLA, lw=1.6, weight="bold")

    # Online Cache-Write & Decode strip
    bg_on = mpatches.FancyBboxPatch(
        (0.15, 0.3), 9.7, 3.25, boxstyle="round,pad=0.05,rounding_size=0.15",
        facecolor="#FFFDF8", edgecolor="#D8CEBC", linewidth=0.9, linestyle="--",
    )
    ax0.add_patch(bg_on)
    ax0.text(0.35, 3.26, "ONLINE (zero runtime Hadamard, 0 per-token scale)", fontsize=7.0,
             fontweight="bold", color="#7A5A1A")
    box(0.35, 2.05, 1.75, 0.92, "Hidden $x_t$\n$\\cdot\\,(W_K^{\\mathrm{fused}})^\\top$", fc="#F5F7FA", ec="#555555")
    arrow(2.2, 2.51, 2.65, 2.51)
    box(2.7, 2.05, 2.45, 0.92, "$\\mathrm{RMSNorm}_r(c_t;\\,\\frac{d}{r}\\epsilon)$\nExact sphere $\\|\\hat{z}_t\\|_2=\\sqrt{r}$", fc="#E8F6EF", ec=C_QKM)
    arrow(5.25, 2.51, 5.7, 2.51)
    box(5.75, 2.05, 2.0, 0.92, "Fixed 4b\nLloyd-Max\n0 scale bits", fc="#D6E9FA", ec=C_SMLA, lw=1.6, weight="bold")
    arrow(7.85, 2.51, 8.25, 2.51)
    box(8.3, 2.05, 1.35, 0.92, "KV Cache\n$r=64, 4\\mathrm{b}$\n($8\\times$ less)", fc="#FCEEE8", ec=C_TQ, weight="bold")

    # Query path
    box(0.35, 0.65, 4.75, 0.95,
        "NoPE Query Absorption (0 KV reconstruct):\n"
        "$\\tilde{q}_T = \\sqrt{d/r}\\,\\widetilde{U}_K^\\top(\\gamma_k \\odot \\tilde{q}_{\\mathrm{norm},T})$",
        fc="#E8F1FA", ec=C_SMLA, fs=6.7)
    arrow(5.2, 1.12, 5.75, 1.12)
    box(5.8, 0.65, 3.85, 0.95,
        "Direct Latent Attention $\\langle \\tilde{q}_T, \\hat{z}_t \\rangle$\n"
        "(RoPE: $\\gamma_k \\odot \\sqrt{d/r}\\,\\widetilde{U}_K \\hat{z}_t$ pre-RoPE)",
        fc="#F2F2F2", ec="#555555", fs=6.6)
    arrow(8.97, 1.98, 8.97, 1.65, color=C_TQ)

    # --- Panel B: Sub-2.5b Rate-Distortion Crossover ---
    ax1 = fig.add_subplot(gs[1])
    # Shaded crossover region
    ax1.axvspan(0.4, 2.6, color="#E8F3FC", alpha=0.55, zorder=0)
    ax1.axvspan(3.5, 4.7, color="#F7F1E5", alpha=0.55, zorder=0)
    ax1.text(1.45, 1.55, "SphereMLA\nwins (7×–32×)", ha="center", va="top",
             fontsize=6.9, color=C_SMLA, fontweight="bold")
    ax1.text(4.1, 1.55, "Full-rank\nwins (4×)", ha="center", va="top",
             fontsize=6.8, color="#8A5A00", fontweight="bold")

    smla_keys = ["K_0sc_smla_r16_4b", "K_0sc_smla_r32_4b", "K_0sc_smla_r64_4b"]
    smla_pts = [mean_global_scheme(c_data, k) for k in smla_keys]
    ax1.plot([p[0] for p in smla_pts], [p[1] for p in smla_pts], "-o",
             color=C_SMLA, lw=2.2, ms=6.2, label="SphereMLA (0-sc sphere, fused)", zorder=5)
    for (bpd, kl, _), lbl, off in zip(smla_pts, ["r=16,4b", "r=32,4b", "r=64,4b"], [(-2, -13), (-22, -13), (-16, -13)]):
        ax1.annotate(lbl, (bpd, kl), xytext=off, textcoords="offset points",
                     fontsize=6.4, color=C_SMLA, fontweight="bold")

    qkm_pts = [mean_global_scheme(c_data, k) for k in ["K_1sc_ball_r32_4b", "K_1sc_ball_r64_4b"]]
    ax1.plot([p[0] for p in qkm_pts], [p[1] for p in qkm_pts], "--s",
             color=C_QKM, lw=1.4, ms=4.8, label="QK-Normed MLA (1-sc ball)")

    tq_pts = [mean_global_scheme(c_data, k) for k in ["K_turboq_h_1b_r128", "K_turboq_h_2b_r128", "K_turboq_h_3b_r128", "K_turboq_h_4b_r128"]]
    ax1.plot([p[0] for p in tq_pts], [p[1] for p in tq_pts], "-^",
             color=C_TQ, lw=1.7, ms=5.2, label="TurboQuant-H (d=128)")

    kivi_pts = [mean_global_scheme(c_data, k) for k in ["K_kivi_2b_g64", "K_kivi_4b_g64"]]
    ax1.plot([p[0] for p in kivi_pts], [p[1] for p in kivi_pts], "-D",
             color=C_KIVI, lw=1.6, ms=4.8, label="KIVI (per-ch K, g64)")

    kvq_pts = [mean_global_scheme(c_data, k) for k in ["K_kvquant_2b_g64", "K_kvquant_4b_g64"]]
    ax1.plot([p[0] for p in kvq_pts], [p[1] for p in kvq_pts], ":v",
             color=C_KVQ, lw=1.4, ms=4.8, label="Pre-RoPE KVQuant (g64)")

    ax1.set_yscale("log")
    ax1.set_xlim(0.35, 4.75)
    ax1.set_ylim(0.005, 2.2)
    ax1.set_xlabel("Effective Key Bits / Element (incl. all scale/zero metadata)")
    ax1.set_ylabel("Mean Attention KL($P_{\\mathrm{FP16}} \\| P$)  [log]")
    ax1.set_title("(b) Glimmer 1.5 (6 Global-NoPE Layers, Held-Out)", loc="left", pad=8)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")

    fig.subplots_adjust(left=0.02, right=0.985, top=0.89, bottom=0.14)
    fig.savefig(OUT_DIR / "fig1_architecture_crossover.pdf")
    fig.savefig(OUT_DIR / "fig1_architecture_crossover.png", dpi=180)
    plt.close(fig)


def make_fig2(b_data: dict, d2_data: dict):
    """Fig 2: Qwen3-0.6B 28L iso-bit K, Joint K+V, 1b collapse, V asymmetry & Glimmer xKV."""
    rows = {r["name"]: r for r in d2_data["e2e_all_28_layers"]}
    fp16_ppl = rows["K_fp16_ref"]["ppl"]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.35), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})

    # Panel A: Iso-bit 2.00b K + 2.25b Joint K+V PPL
    ax = axes[0]
    labels = [
        "FP16\n(16b)",
        "sMLA\nr64,4b\n(2.0b K)",
        "SVDq\nr56,4b\n(2.0b K)",
        "TQ-H\n2b\n(2.0b K)",
        "KIVI\n2b\n(2.5b K)",
        "sMLA+\nV_had2\n(2.25b)",
        "TQ-H+\nV_2b\n(2.25b)",
        "KIVI+\nV_2b\n(2.50b)",
    ]
    keys = [
        "K_fp16_ref", "K_smla_r64_4b", "K_svdq_ball_r56_4b_iso2b", "K_tq_h_2b",
        "K_kivi_2b", "KV_smla_r64_4b_V_had2_g64", "KV_tq_h_2b_V_2b_g64", "KV_kivi_2b_V_2b_g64",
    ]
    colors = [C_KVQ, C_SMLA, C_SVDQ, C_TQ, C_KIVI, C_SMLA, C_TQ, C_KIVI]
    vals = [rows[k]["ppl"] for k in keys]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=colors, width=0.68, edgecolor="white", linewidth=0.6)
    ax.axvline(4.5, color="#AAAAAA", ls="--", lw=0.9)
    ax.axhline(fp16_ppl, color=C_KVQ, ls=":", lw=0.9)
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 4, f"{v:.0f}",
                ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.1)
    ax.set_ylim(0, 268)
    ax.set_ylabel("Held-Out Perplexity (lower = better)")
    ax.set_title("(a) Qwen3-0.6B (28L) Iso-Bit PPL", loc="left")

    # Panel B: Extreme 1.0b Collapse Prevention + Asymmetric V Law (log PPL)
    ax = axes[1]
    l2 = [
        "sMLA\nr64,2b\n(1.0b K)",
        "TQ-H\n1b\n(1.0b K)",
        "sMLA K\n+V_2b\n(1.75b)",
        "TQ-H 1b\n+V_2b\n(1.75b)",
        "sMLA K\n+V_had2\n(2.25b)",
        "sMLA K\n+V r64\n(2.125b)",
    ]
    k2 = [
        "K_smla_r64_2b", "K_tq_h_1b", "KV_smla_r64_2b_V_2b_g64",
        "KV_tq_h_1b_V_2b_g64", "KV_smla_r64_4b_V_had2_g64", "KV_smla_r64_4b_V_r64_4b",
    ]
    c2 = [C_SMLA, C_TQ, C_SMLA_LT, C_TQ, C_SMLA, "#8B0000"]
    v2 = [rows[k]["ppl"] for k in k2]
    x2 = np.arange(len(l2))
    bars2 = ax.bar(x2, v2, color=c2, width=0.66, edgecolor="white", linewidth=0.6)
    ax.axvline(3.5, color="#AAAAAA", ls="--", lw=0.9)
    for rect, v in zip(bars2, v2):
        ax.text(rect.get_x() + rect.get_width() / 2, v * 1.12, f"{v:.0f}",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(40, 14000)
    ax.set_xticks(x2)
    ax.set_xticklabels(l2, fontsize=6.3)
    ax.set_ylabel("Held-Out Perplexity [log scale]")
    ax.set_title("(b) 1b Collapse & Low-Rank V Failure", loc="left")

    # Panel C: Glimmer 13L Global-NoPE xKV negative finding
    ax = axes[2]
    xkv_k = b_data["xkv_global_nope_13"]["k_proj"]
    xkv_v = b_data["xkv_global_nope_13"]["v_proj"]
    lbls_c = ["Per-Layer\nr=128", "xKV Shared\nr=128", "Top-64\nOverlap", "Random\nOverlap"]
    k_vals = [xkv_k["per_layer_mean_energy_at_r"]["128"], xkv_k["shared_out_energy_at_r"]["128"],
              xkv_k["consec_top64_overlap_mean"], 0.25]
    v_vals = [xkv_v["per_layer_mean_energy_at_r"]["128"], xkv_v["shared_out_energy_at_r"]["128"],
              xkv_v["consec_top64_overlap_mean"], 0.25]
    xc = np.arange(len(lbls_c))
    w = 0.36
    b1 = ax.bar(xc - w / 2, k_vals, w, color=C_SMLA, label="k_proj (13L)")
    b2 = ax.bar(xc + w / 2, v_vals, w, color=C_KIVI, label="v_proj (13L)")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.015, f"{h:.2f}",
                ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(lbls_c, fontsize=6.6)
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("Energy Fraction / Grassmann Overlap")
    ax.set_title("(c) xKV Negative (Glimmer 13L)", loc="left")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.22, wspace=0.28)
    fig.savefig(OUT_DIR / "fig2_qwen3_e2e_asymmetry.pdf")
    fig.savefig(OUT_DIR / "fig2_qwen3_e2e_asymmetry.png", dpi=180)
    plt.close(fig)


def make_fig3(b_data: dict, d1_data: dict):
    """Fig 3: Glimmer 202k-vocab KL + honest CPU latency (all cols) + 128K KV memory ledger."""
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.35), gridspec_kw={"width_ratios": [1.08, 1.15, 0.97]})

    # Panel A: Glimmer 202k-vocab KL (L50+L51 -> exact RMSNorm(w) -> lm_head)
    e2e = {r["name"]: r for r in d1_data["glimmer_e2e_202k_logits_L50_L51"]}
    ax = axes[0]
    items = [
        ("sMLA\nr64,4b\n(K)", "K_smla_r64_4b_V_fp16", C_SMLA),
        ("KIVI\n2b\n(K)", "K_kivi_2b_V_fp16", C_KIVI),
        ("TQ-H\n2b\n(K)", "K_tq_h_2b_V_fp16", C_TQ),
        ("sMLA\n+V4b\n(3.25b)", "KV_~4.2b_smla_r64_4b_V_4b_g64", C_SMLA_LT),
        ("sMLA\n+Vr64\n(2.13b)", "KV_~2.2b_smla_r64_4b_V_r64_4b", C_SMLA),
        ("KIVI\n2b\n(2.50b)", "KV_~2.5b_kivi_2b_V_2b_g64", C_KIVI),
        ("TQ-H\n2b\n(2.25b)", "KV_~2.2b_tq_h_2b_V_2b_g64", C_TQ),
    ]
    x = np.arange(len(items))
    vals = [e2e[k]["vocab_kl_mean"] for _, k, _ in items]
    bars = ax.bar(x, vals, color=[c for _, _, c in items], width=0.66, edgecolor="white", linewidth=0.6)
    ax.axvline(2.5, color="#AAAAAA", ls="--", lw=0.9)
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.00018, f"{v:.4f}",
                ha="center", va="bottom", fontsize=5.6, rotation=0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _, _ in items], fontsize=6.0)
    ax.set_ylim(0, 0.0072)
    ax.set_ylabel("202k-Vocab KL (lower = better)")
    ax.set_title("(a) Glimmer L50+51 End-to-End KL", loc="left")

    # Panel B: Honest CPU decode latency (ALL columns incl. fp32_d128 & smla_r64_fp32)
    ax = axes[1]
    t8 = d1_data["cpu_decode_latency_ms"]["T8192"]
    t32 = d1_data["cpu_decode_latency_ms"]["T32768"]
    lat_keys = [
        ("FP32\nd=128", "fp32_d128_ms"),
        ("sMLA\nr64 FP32", "smla_r64_fp32_ms"),
        ("sMLA\nr32 LUT*", "smla_r32_4b_fused_ms"),
        ("sMLA\nr64 LUT*", "smla_r64_4b_fused_ms"),
        ("TQ-H 2b\nq-rot*", "tq_h_2b_q_rot_ms"),
        ("TQ-H 2b\nunfused*", "tq_h_2b_unfused_ms"),
        ("KIVI\n2b*", "kivi_2b_ms"),
    ]
    xl = np.arange(len(lat_keys))
    w = 0.37
    v8 = [t8[k] for _, k in lat_keys]
    v32 = [t32[k] for _, k in lat_keys]
    b1 = ax.bar(xl - w / 2, v8, w, color=C_SMLA_LT, label="T = 8K")
    b2 = ax.bar(xl + w / 2, v32, w, color=C_SMLA, label="T = 32K")
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.9, f"{h:.1f}",
                ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(xl)
    ax.set_xticklabels([l for l, _ in lat_keys], fontsize=6.0)
    ax.set_ylim(0, 52)
    ax.set_ylabel("Decode Attn Latency (ms, 1 KV grp)")
    ax.set_title("(b) CPU Latency (*Python LUT gather)", loc="left")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel C: Exact 128K Hybrid KV Memory Ledger (MB)
    ax = axes[2]
    m128 = b_data["memory_ledger_mb"]["128K"]
    mem_items = [
        ("Naive 52L\nFP16", m128["naive_52L_full_fp16"]["total_mb"], C_KVQ),
        ("SWA-2K\nFP16", m128["hybrid_win2048_fp16_baseline"]["total_mb"], C_KIVI),
        ("Loc FP16\n+Glob 4b", m128["hybrid_local_fp16_global_int4_g64"]["total_mb"], C_SMLA_LT),
        ("Loc FP16\n+Glob 2b", m128["hybrid_local_fp16_global_int2had_g64"]["total_mb"], C_QKM),
        ("Loc 4b\n+Glob 2b", m128["hybrid_local_int4_global_int2had_g64"]["total_mb"], C_SMLA),
    ]
    xm = np.arange(len(mem_items))
    mv = [v for _, v, _ in mem_items]
    bars = ax.bar(xm, mv, color=[c for _, _, c in mem_items], width=0.62, edgecolor="white", linewidth=0.6)
    for rect, v in zip(bars, mv):
        lbl = f"{v/1024:.2f} GB" if v >= 1000 else f"{v:.0f} MB"
        ax.text(rect.get_x() + rect.get_width() / 2, v + 140, lbl,
                ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels([l for l, _, _ in mem_items], fontsize=6.4)
    ax.set_ylim(0, 7900)
    ax.set_ylabel("Total KV Cache Size (MB)")
    ax.set_title("(c) Glimmer 1.5 @ 128K Context", loc="left")

    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.22, wspace=0.29)
    fig.savefig(OUT_DIR / "fig3_glimmer_vocab_latency_memory.pdf")
    fig.savefig(OUT_DIR / "fig3_glimmer_vocab_latency_memory.png", dpi=180)
    plt.close(fig)


def make_fig4(c_data: dict):
    """Fig 4: Log-scale qk_norm commutation error + 0-scalar sphere vs 1-scalar ball KL."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel A: Log-scale commutation error (r=64 across L03, L19, L39, L51)
    ax = axes[0]
    comm = [r for r in c_data["commutation_proof"] if r["r"] == 64]
    layers = [f"L{r['layer']:02d}" for r in comm]
    ortho_ex = [r["ortho_max_abs_err_exact_eps"] for r in comm]
    ortho_st = [r["ortho_max_abs_err_std_eps"] for r in comm]
    non_ortho = [r["non_ortho_max_abs_err"] for r in comm]
    x = np.arange(len(layers))
    w = 0.26
    ax.bar(x - w, ortho_ex, w, color=C_SMLA, label="Orthonormal $U_K$, scaled $\\epsilon'=\\frac{d}{r}\\epsilon$")
    ax.bar(x, ortho_st, w, color=C_SMLA_LT, label="Orthonormal $U_K$, unscaled $\\epsilon$")
    ax.bar(x + w, non_ortho, w, color=C_TQ, label="Non-orthonormal (TransMLA/Palu)")
    for i, (oe, no) in enumerate(zip(ortho_ex, non_ortho)):
        ax.text(i - w, oe * 1.9, f"{oe:.1e}", ha="center", va="bottom", fontsize=5.8, rotation=0, color=C_SMLA, fontweight="bold")
        ax.text(i + w, no * 1.5, f"{no:.1f}", ha="center", va="bottom", fontsize=6.2, color=C_TQ, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(3e-7, 2500)
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_ylabel("Max $|\\mathrm{RMSNorm}_d(U_K c) - \\mathrm{RHS}|$  [log]")
    ax.set_title("(a) $qk$-Norm Commutation Proof ($r=64$)", loc="left")
    ax.legend(loc="upper center", ncol=1, bbox_to_anchor=(0.5, 0.99), frameon=True, framealpha=0.95, fontsize=6.1)

    # Panel B: 0-scalar sphere vs 1-scalar ball KL across ranks (mean of 6 Global-NoPE)
    ax = axes[1]
    groups = [
        ("r=64\nFP16", "K_0sc_sphere_r64_fp16", "K_1sc_ball_r64_fp16"),
        ("r=64\n4-bit", "K_0sc_smla_r64_4b", "K_1sc_ball_r64_4b"),
        ("r=64\n2-bit", "K_0sc_smla_r64_2b", "K_1sc_ball_r64_2b"),
        ("r=32\nFP16", "K_0sc_sphere_r32_fp16", "K_1sc_ball_r32_fp16"),
        ("r=32\n4-bit", "K_0sc_smla_r32_4b", "K_1sc_ball_r32_4b"),
        ("r=16\nFP16", "K_0sc_sphere_r16_fp16", "K_1sc_ball_r16_fp16"),
    ]
    xg = np.arange(len(groups))
    w2 = 0.36
    v_sph = [mean_global_scheme(c_data, k0)[1] for _, k0, _ in groups]
    v_bal = [mean_global_scheme(c_data, k1)[1] for _, _, k1 in groups]
    b1 = ax.bar(xg - w2 / 2, v_sph, w2, color=C_SMLA, label="0-scalar Sphere ($-0.125$ bpd)")
    b2 = ax.bar(xg + w2 / 2, v_bal, w2, color=C_QKM, label="1-scalar Ball (QK-Normed MLA)")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.012, f"{h:.3f}",
                ha="center", va="bottom", fontsize=5.3, rotation=90)
    ax.set_xticks(xg)
    ax.set_xticklabels([g for g, _, _ in groups], fontsize=7.0)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Mean Attention KL($P_{\\mathrm{FP16}} \\| P$)")
    ax.set_title("(b) 0-Scalar Sphere vs. 1-Scalar Ball (6 Global-NoPE)", loc="left")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.19, wspace=0.25)
    fig.savefig(OUT_DIR / "fig4_norm_commutation_error.pdf")
    fig.savefig(OUT_DIR / "fig4_norm_commutation_error.png", dpi=180)
    plt.close(fig)


def main():
    b, c, d1, d2 = load_jsons()
    make_fig1(c)
    make_fig2(b, d2)
    make_fig3(b, d1)
    make_fig4(c)
    print(f"Generated fig1..fig4 (.pdf + .png) in {OUT_DIR}")


if __name__ == "__main__":
    main()

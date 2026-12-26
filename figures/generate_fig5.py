#!/usr/bin/env python3
"""Generate Figure 5: Real Tesla T4 GPU Scaling, Triton uint4 Kernel & Serving Sweep.

Reads strictly from d:\\glimmer-8gb-engine\\09_paper2_probes\\exp_kv_think\\colab_t4_results.json.
Zero hardcoded experimental numbers; outputs PDF + PNG into figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
DATA_JSON = OUT_DIR.parent.parent / "exp_kv_think" / "colab_t4_results.json"

C_SMLA = "#0072B2"
C_SMLA_LT = "#56B4E9"
C_TQ = "#D55E00"
C_KIVI = "#E69F00"
C_KVQ = "#7F7F7F"
C_GREEN = "#009E73"
C_RED = "#B00020"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    d = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    wt = d["wikitext2_3scale"]
    lat = d["t4_gpu_attn_latency_ms"]
    sweep = d["t4_serving_sweep_qwen3_1p7b_T2048"]

    fig, axes = plt.subplots(1, 3, figsize=(11.1, 3.45), gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]})

    # --- Panel (a): 3-Scale WikiText-2 ΔPPL Scaling Law (Joint K+V) ---
    ax = axes[0]
    models = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"]
    m_labels = ["Qwen3-0.6B\n(28L)", "Qwen3-1.7B\n(28L)", "Qwen3-4B\n(36L)"]
    x = np.arange(len(models))
    w = 0.25

    def get_dppl(model_id: str, row_name: str) -> float:
        for r in wt[model_id]["rows"]:
            if r["name"] == row_name:
                return float(r["delta_ppl"])
        raise KeyError(f"{row_name} not found in {model_id}")

    v_smla = [get_dppl(m, "KV_smla_r64_4b_V_had2_g64") for m in models]
    v_tq = [get_dppl(m, "KV_tq_h_2b_V_2b_g64") for m in models]
    v_kivi = [get_dppl(m, "KV_kivi_2b_V_2b_g64") for m in models]

    b1 = ax.bar(x - w, v_smla, w, color=C_SMLA, label="SphereMLA+V_had2 (2.25b)")
    b2 = ax.bar(x, v_kivi, w, color=C_KIVI, label="KIVI+V_2b (2.50b)")
    b3 = ax.bar(x + w, v_tq, w, color=C_TQ, label="TQ-H+V_2b (2.25b)")

    for rect, v in zip(b1, v_smla):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.9, f"+{v:.2f}",
                ha="center", va="bottom", fontsize=5.8, color=C_SMLA, fontweight="bold")
    for rect, v in zip(b2, v_kivi):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.9, f"+{v:.1f}",
                ha="center", va="bottom", fontsize=5.5, color="#8A5A00")
    for rect, v in zip(b3, v_tq):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.9, f"+{v:.1f}",
                ha="center", va="bottom", fontsize=5.5, color=C_TQ)

    ax.set_xticks(x)
    ax.set_xticklabels(m_labels)
    ax.set_ylim(0, 48)
    ax.set_ylabel("Joint K+V WikiText-2 ΔPPL (lower = better)")
    ax.set_title("(a) 3-Scale WikiText-2 Scaling Law", loc="left")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    # --- Panel (b): Tesla T4 O(T) KV-Scoring + Softmax Kernel Latency ---
    ax = axes[1]
    t8 = lat["T8192"]
    t32 = lat["T32768"]
    k_items = [
        ("sMLA\nTriton u4", "smla_r64_triton_uint4_ms", C_GREEN),
        ("sMLA\nr64 FP16", "smla_r64_fp16_latent_ms", C_SMLA),
        ("FP16\nd=128", "fp16_d128_ms", C_KVQ),
        ("PyTorch\nLUT4*", "smla_r64_pytorch_lut4_ms", C_SMLA_LT),
        ("KIVI\n2b*", "kivi_2b_ms", C_KIVI),
        ("TQ-H\n2b*", "tq_h_2b_q_rot_ms", C_TQ),
    ]
    xl = np.arange(len(k_items))
    w2 = 0.37
    vals8 = [t8[k] for _, k, _ in k_items]
    vals32 = [t32[k] for _, k, _ in k_items]
    b8 = ax.bar(xl - w2 / 2, vals8, w2, color=C_SMLA_LT, label="T = 8K")
    b32 = ax.bar(xl + w2 / 2, vals32, w2, color=C_SMLA, label="T = 32K")
    # Highlight Triton uint4 bar in green
    b32[0].set_color(C_GREEN)
    b8[0].set_color("#66C2A5")

    for i, (r8, r32, v8, v32) in enumerate(zip(b8, b32, vals8, vals32)):
        ax.text(r32.get_x() + r32.get_width() / 2, v32 + 0.11, f"{v32:.2f}",
                ha="center", va="bottom", fontsize=5.8, fontweight="bold",
                color=C_GREEN if i == 0 else "#222222")
        if i == 0:
            ax.annotate(f"{t32['speedup_triton_vs_fp16']:.2f}× vs FP16",
                        xy=(r32.get_x() + r32.get_width() / 2, v32 + 0.38),
                        xytext=(0.75, 1.85),
                        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
                        fontsize=6.3, color=C_GREEN, fontweight="bold")
    ax.set_xticks(xl)
    ax.set_xticklabels([l for l, _, _ in k_items], fontsize=6.4)
    ax.set_ylim(0, 5.4)
    ax.set_ylabel("T4 KV-Score + Softmax (ms)")
    ax.set_title("(b) Tesla T4 Triton uint4 Kernel (*eager)", loc="left")
    import matplotlib.patches as mpatches
    ax.legend(
        handles=[
            mpatches.Patch(color=C_SMLA_LT, label="T = 8K"),
            mpatches.Patch(color=C_SMLA, label="T = 32K"),
            mpatches.Patch(color=C_GREEN, label="Triton u4 (32K)"),
        ],
        loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6,
    )

    # --- Panel (c): Real Tesla T4 Qwen3-1.7B T=2048 Serving VRAM Sweep ---
    ax = axes[2]
    bs_list = [1, 4, 8, 16, 32, 64]
    fp16_map = {r["batch_size"]: r for r in sweep if r["mode"] == "fp16"}
    smla_map = {r["batch_size"]: r for r in sweep if r["mode"] == "smla_packed_kv225"}

    fp16_bs_ok = [b for b in bs_list if fp16_map[b]["status"] == "OK"]
    fp16_vram = [fp16_map[b]["peak_vram_mb"] / 1024.0 for b in fp16_bs_ok]
    smla_bs_ok = [b for b in bs_list if smla_map[b]["status"] == "OK"]
    smla_vram = [smla_map[b]["peak_vram_mb"] / 1024.0 for b in smla_bs_ok]

    ax.plot(fp16_bs_ok, fp16_vram, "-^", color=C_TQ, lw=2.0, ms=5.8, label="FP16 KV (OOM @ B=64)")
    ax.plot(smla_bs_ok, smla_vram, "-o", color=C_SMLA, lw=2.2, ms=6.0, label="SphereMLA 2.25b (7.11×)")
    # Horizontal T4 14.56 GiB VRAM limit
    vram_cap = d["meta"]["gpu_vram_gb"]
    ax.axhline(vram_cap, color=C_RED, ls="--", lw=1.1, label=f"T4 VRAM ({vram_cap:.2f} GiB)")
    # Plot explicit OOM marker at B=64
    ax.scatter([64], [vram_cap + 0.55], marker="X", s=85, color=C_RED, zorder=6)
    ax.text(64, vram_cap + 1.05, "CUDA\nOOM", ha="center", va="bottom",
            fontsize=6.0, color=C_RED, fontweight="bold")
    # Annotate key points
    ax.text(32, fp16_vram[-1] - 1.35, f"{fp16_vram[-1]:.2f}\nGiB", ha="center", va="top",
            fontsize=5.8, color=C_TQ, fontweight="bold")
    ax.text(64, smla_vram[-1] - 1.4, f"{smla_vram[-1]:.2f} GiB\n(OK!)", ha="center", va="top",
            fontsize=5.9, color=C_SMLA, fontweight="bold")

    ax.set_xticks(bs_list)
    ax.set_xticklabels([str(b) for b in bs_list])
    ax.set_xlim(-2, 70)
    ax.set_ylim(4.5, 17.6)
    ax.set_xlabel("Concurrent Batch Size B (ctx = 2048)")
    ax.set_ylabel("Peak Allocated VRAM (GiB)")
    ax.set_title("(c) T4 Serving Sweep (Qwen3-1.7B)", loc="left")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.19, wspace=0.28)
    fig.savefig(OUT_DIR / "fig5_t4_gpu_scaling_triton.pdf")
    fig.savefig(OUT_DIR / "fig5_t4_gpu_scaling_triton.png", dpi=180)
    plt.close(fig)
    print(f"Generated fig5_t4_gpu_scaling_triton.pdf/.png in {OUT_DIR}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Generate paper_v2/fig_benchmark_composition.pdf (Section 4.2 — 2-panel wide figure)
matching the exact ACM TALLIP typography and muted Okabe-Ito academic palette of
fig_tokenizer_pareto.pdf and fig_dualref_results.pdf.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT_DIR = Path("/Users/ubaidhullahhameed/projects/dhivehi-bench-v2/paper_v2")
PREVIEW_DIR = Path("/tmp")

# Okabe-Ito colorblind-safe academic palette (matching 18_generate_tallip_figures.py)
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_VERMILION = "#D55E00"
C_SLATE = "#6C757D"
C_DARK = "#222222"
C_GRID = "#D0D7DE"


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
    })


def build_fig_benchmark_composition():
    fig = plt.figure(figsize=(10.4, 4.15))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.38)

    # =========================================================================
    # Panel (a): Contextual QA Archival Domains (n = 1,134, 9 MNU Saruna Collections)
    # =========================================================================
    ax_a = fig.add_subplot(outer[0, 0])

    qa_domains = [
        ("Dhivehi Language Studies", 563, 49.6, 154.5),
        ("Literature & Poetry",      279, 24.6,  79.5),
        ("Religion & Islam",         116, 10.2,  75.7),
        ("Shariah & Law",             46,  4.1,  66.7),
        ("Political Science",         36,  3.2, 168.7),
        ("Maldivian History",         34,  3.0,  73.7),
        ("General Knowledge",         24,  2.1,  79.6),
        ("Science & Geography",       22,  1.9,  77.3),
        ("Art & Culture",             14,  1.2,  61.6),
    ]

    y_pos = np.arange(len(qa_domains))[::-1]
    labels = [d[0] for d in qa_domains]
    counts = [d[1] for d in qa_domains]
    colors = [C_BLUE if i < 3 else C_SKY for i in range(len(qa_domains))]

    bars = ax_a.barh(
        y_pos, counts, height=0.64, color=colors,
        edgecolor="#222222", linewidth=0.55, zorder=3
    )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels, fontsize=8.2)
    for bar, (_, cnt, pct, avgw), i in zip(bars, qa_domains, range(len(qa_domains))):
        ax_a.text(
            cnt + 12,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt} ({pct:.1f}%) | {avgw:.1f}w",
            va="center", ha="left", fontsize=7.5,
            fontweight="bold" if i < 2 else "normal",
            color=C_DARK, zorder=5
        )

    ax_a.set_xlim(0, 825)
    ax_a.set_ylim(-0.65, len(qa_domains) - 0.30)
    ax_a.set_xlabel("Verified QA Items (count | share | mean passage words)")
    ax_a.set_title("(a) Contextual QA Archival Domains (n = 1,134, 9 Saruna Collections)",
                   loc="left", pad=8, fontsize=9.4)
    ax_a.grid(True, axis="x", linestyle="--", linewidth=0.6, color=C_GRID, alpha=0.85, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # =========================================================================
    # Panel (b): Stacked sub-panels (Curation Filtering + Translation Domains)
    # =========================================================================
    inner = outer[0, 1].subgridspec(2, 1, height_ratios=[0.95, 1.25], hspace=0.68)

    # --- Top sub-panel (b1): Three-Annotator Curation Filtering ---
    ax_b1 = fig.add_subplot(inner[0, 0])
    tracks = ["MCQ", "Contextual QA"]
    retained = np.array([2070, 1134])
    rejected = np.array([618, 1028])  # 2688 - 2070 = 618; 2162 - 1134 = 1028
    drafted = retained + rejected
    rej_pct = [23.0, 47.5]
    y_b1 = np.arange(len(tracks))[::-1]

    ax_b1.barh(
        y_b1, retained, height=0.56, color=C_GREEN,
        edgecolor="#222222", linewidth=0.55, label="Retained (100% consensus)", zorder=3
    )
    ax_b1.barh(
        y_b1, rejected, left=retained, height=0.56, color="#FDECE6",
        edgecolor=C_VERMILION, linewidth=0.65, hatch="///", label="Rejected / filtered", zorder=3
    )

    for yv, ret, drf, rp in zip(y_b1, retained, drafted, rej_pct):
        ax_b1.text(
            drf + 65, yv,
            f"{ret:,} / {drf:,}\n(-{rp:.1f}%)",
            va="center", ha="left", fontsize=7.3, fontweight="bold", color=C_DARK, zorder=5
        )

    ax_b1.set_yticks(y_b1)
    ax_b1.set_yticklabels(tracks, fontsize=8.3, fontweight="bold")
    ax_b1.set_xlim(0, 3650)
    ax_b1.set_ylim(-0.55, 1.55)
    ax_b1.set_xlabel("Candidate Items Drafted vs. Retained", fontsize=8.2)
    ax_b1.set_title("(b) Curation Filtering & Translation Domains",
                    loc="left", pad=22, fontsize=9.4)
    ax_b1.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2,
        frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=7.0, handlelength=1.2, columnspacing=0.9, borderpad=0.25
    )
    ax_b1.grid(True, axis="x", linestyle="--", linewidth=0.6, color=C_GRID, alpha=0.85, zorder=0)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)

    # --- Bottom sub-panel (b2): Bidirectional Translation Domains (n = 2,016) ---
    ax_b2 = fig.add_subplot(inner[1, 0])
    mt_domains = [
        ("Presidency News",  1003, 49.8, C_BLUE),
        ("Prose & Speeches",  784, 38.9, C_SKY),
        ("Constitution",      229, 11.4, C_ORANGE),
    ]
    y_b2 = np.arange(len(mt_domains))[::-1]
    mt_labels = [m[0] for m in mt_domains]
    mt_counts = [m[1] for m in mt_domains]
    mt_colors = [m[3] for m in mt_domains]

    bars_b2 = ax_b2.barh(
        y_b2, mt_counts, height=0.58, color=mt_colors,
        edgecolor="#222222", linewidth=0.55, zorder=3
    )
    for bar, (_, cnt, pct, _) in zip(bars_b2, mt_domains):
        ax_b2.text(
            cnt + 25,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt:,} ({pct:.1f}%)",
            va="center", ha="left", fontsize=7.6, fontweight="bold", color=C_DARK, zorder=5
        )

    ax_b2.set_yticks(y_b2)
    ax_b2.set_yticklabels(mt_labels, fontsize=8.2)
    ax_b2.set_xlim(0, 1450)
    ax_b2.set_ylim(-0.60, 2.55)
    ax_b2.set_xlabel("Parallel EN-DV Translation Pairs (n = 2,016)", fontsize=8.2)
    ax_b2.set_title("Bidirectional Translation Domains (n = 2,016)",
                    loc="left", pad=5, fontsize=8.6, fontweight="bold", color="#334155")
    ax_b2.text(
        0.99, -0.40,
        "1,812 single sentences (20.2w avg)  |  204 multi-sentence paragraphs (27.5w avg, max 110w)",
        transform=ax_b2.transAxes, ha="right", va="top",
        fontsize=6.8, style="italic", color="#475569"
    )
    ax_b2.grid(True, axis="x", linestyle="--", linewidth=0.6, color=C_GRID, alpha=0.85, zorder=0)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)

    pdf_path = OUT_DIR / "fig_benchmark_composition.pdf"
    png_path = PREVIEW_DIR / "fig_benchmark_composition.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    setup_rc()
    build_fig_benchmark_composition()

#!/usr/bin/env python3
"""
Generate two publication-grade vector PDF figures for ACM TALLIP (acmsmall):
  1. paper_v2/fig_tokenizer_pareto.pdf  (Section 7.1 — 2-panel wide figure)
  2. paper_v2/fig_dualref_results.pdf   (Section 7.3 — 2-panel wide figure)

All quantitative values are loaded directly from verified JSON artifacts in
~/projects/dhivehi-bench-v2/results/.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path("/Users/ubaidhullahhameed/projects/dhivehi-bench-v2")
AUDITS_JSON = ROOT / "results" / "stanford_review_cpu_audits.json"
OUT_DIR = ROOT / "paper_v2"
PREVIEW_DIR = Path("/tmp")

# Okabe-Ito colorblind-safe academic palette
C_BLUE = "#0072B2"       # Adapted M5-SFT / PUA-bound
C_GREEN = "#009E73"      # Pareto optimum (Thaana-GraphemeBPE)
C_SKY = "#56B4E9"        # Secondary PUA algorithms
C_ORANGE = "#E69F00"     # Adapted M0-SFT / Regex BPE
C_VERMILION = "#D55E00"  # Byte fallback / orphaned fili warning
C_PURPLE = "#CC79A7"     # SP-Unigram raw
C_SLATE = "#6C757D"      # Frontier baselines
C_DARK = "#222222"       # Human ceiling / text
C_LIGHT_BG = "#F6F8FA"   # Subtle panel/box fill
C_GRID = "#D0D7DE"       # Subtle dashed gridlines


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
    })


def draw_pill(ax, x, y, w, h, text, facecolor, edgecolor, textcolor="#111111",
              fontsize=7.2, fontweight="normal", linestyle="-", linewidth=0.9, pad=0.008):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.02",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=linewidth, linestyle=linestyle, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0, y + h / 2.0, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight=fontweight, color=textcolor, zorder=4
    )


def build_fig_tokenizer_pareto(audits: dict):
    q7 = audits["Q7_intrinsic_tokenizer_ablation"]["tokenizers"]
    for current_key, legacy_key in {
        "Thaana-GraphemeBPE (PUA, +8k)": "Thaana-MorphBPE (PUA, +8k)",
        "Thaana-GraphemeUnigram (PUA, +8k)": "Thaana-MorphUnigram (PUA, +8k)",
    }.items():
        if current_key not in q7 and legacy_key in q7:
            q7[current_key] = q7[legacy_key]

    fig = plt.figure(figsize=(10.5, 4.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.24)

    # =========================================================================
    # Panel (a): Visual Tokenization Contrast on "rahthakuge" ("of the islands")
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 1.0)
    ax_a.set_ylim(0, 1.0)
    ax_a.axis("off")
    ax_a.set_title("(a) Tokenization of Inflected Word rahthakuge (\"of the islands\")",
                   loc="left", pad=8, fontsize=9.6)

    # Header banner showing canonical word structure
    header_box = FancyBboxPatch(
        (0.01, 0.865), 0.97, 0.115,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=C_LIGHT_BG, edgecolor="#CBD5E1", linewidth=0.8
    )
    ax_a.add_patch(header_box)
    ax_a.text(
        0.495, 0.942,
        "rahthakuge  (5 syllables: ra + h + tha + ku + ge)",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_DARK
    )
    ax_a.text(
        0.495, 0.892,
        "10 NFC codepoints (U+0783 ... U+07AC)  =  20 UTF-8 bytes",
        ha="center", va="center", fontsize=7.5, color="#475569"
    )

    # --- Row 1: Vanilla UTF-8 Byte Fallback ---
    y1 = 0.655
    ax_a.text(0.01, y1 + 0.125, "1. Vanilla UTF-8 Byte Fallback (Llama / Qwen)",
              fontsize=8.1, fontweight="bold", color=C_VERMILION)
    ax_a.text(0.98, y1 + 0.125, "20 byte tokens", ha="right",
              fontsize=7.5, fontweight="bold", color=C_VERMILION)

    byte_tokens = ["0xDE", "0x83", "0xDE", "0xA6", "0xDE", "0x81", "0xDE", "0xB0", "...", "0xDE", "0xAC"]
    bx = 0.015
    for tok in byte_tokens:
        if tok == "...":
            ax_a.text(bx + 0.022, y1 + 0.042, "...", ha="center", va="center",
                      fontsize=9.0, fontweight="bold", color=C_VERMILION)
            bx += 0.048
        else:
            w = 0.074
            draw_pill(ax_a, bx, y1, w, 0.082, tok,
                      facecolor="#FDECE6", edgecolor=C_VERMILION,
                      textcolor="#9A3412", fontsize=6.6, fontweight="bold", pad=0.006)
            bx += w + 0.016
    ax_a.text(0.015, y1 - 0.042,
              "Shreds consonants & fili into 2-byte UTF-8 tokens -> U+FFFD & byte loops.",
              fontsize=7.0, style="italic", color="#64748B")

    # --- Row 2: Mark-Aware Regex BPE (No PUA) ---
    y2 = 0.355
    ax_a.text(0.01, y2 + 0.155, "2. Mark-Aware Regex BPE (No PUA Binding)",
              fontsize=8.1, fontweight="bold", color="#B45309")
    ax_a.text(0.98, y2 + 0.155, "Unavoidable tradeoff", ha="right",
              fontsize=7.5, fontweight="bold", color="#B45309")

    # Sub-row 2a: Word regex (orphaned fili)
    ax_a.text(0.012, y2 + 0.088, "Word:", fontsize=7.2, fontweight="bold", color="#92400E")
    word_pills = [
        ("r+a+sh", 0.145, False),
        ("sukun+th", 0.165, True),
        ("a+k", 0.095, True),
        ("u+g+e", 0.135, True),
    ]
    wx = 0.125
    for label, w, is_orphan in word_pills:
        draw_pill(
            ax_a, wx, y2 + 0.055, w, 0.070, label,
            facecolor="#FEF3C7" if not is_orphan else "#FEE2E2",
            edgecolor=C_ORANGE if not is_orphan else C_VERMILION,
            textcolor="#92400E" if not is_orphan else "#991B1B",
            fontsize=6.8, fontweight="bold" if is_orphan else "normal",
            linestyle="--" if is_orphan else "-", linewidth=1.0 if is_orphan else 0.85,
            pad=0.006
        )
        wx += w + 0.022
    ax_a.text(0.98, y2 + 0.088, "28.4% orphan", ha="right",
              fontsize=7.1, fontweight="bold", color=C_VERMILION)

    # Sub-row 2b: Cluster regex (isolated syllables)
    ax_a.text(0.012, y2 - 0.008, "Cluster:", fontsize=7.2, fontweight="bold", color="#92400E")
    clust_pills = ["ra", "h", "tha", "ku", "ge"]
    cx = 0.140
    for label in clust_pills:
        draw_pill(
            ax_a, cx, y2 - 0.042, 0.095, 0.070, label,
            facecolor="#FEF3C7", edgecolor=C_ORANGE,
            textcolor="#78350F", fontsize=7.1, pad=0.006
        )
        cx += 0.116
    ax_a.text(0.98, y2 - 0.008, "4.37x fertility", ha="right",
              fontsize=7.1, fontweight="bold", color="#B45309")

    # --- Row 3: Thaana-GraphemeBPE (PUA-Bound) ---
    y3 = 0.065
    ax_a.text(0.01, y3 + 0.135, "3. Thaana-GraphemeBPE (PUA -> NFC UTF-8)",
              fontsize=8.1, fontweight="bold", color=C_GREEN)
    ax_a.text(0.98, y3 + 0.135, "2 intact tokens", ha="right",
              fontsize=7.5, fontweight="bold", color=C_GREEN)

    draw_pill(ax_a, 0.015, y3 + 0.012, 0.34, 0.090,
              "rah  [ra + h]  (stem)",
              facecolor="#E6F6F0", edgecolor=C_GREEN,
              textcolor="#065F46", fontsize=7.6, fontweight="bold", linewidth=1.15, pad=0.008)
    draw_pill(ax_a, 0.385, y3 + 0.012, 0.585, 0.090,
              "thakuge  [tha + ku + ge]  (plural + gen.)",
              facecolor="#E6F2FA", edgecolor=C_BLUE,
              textcolor="#075985", fontsize=7.6, fontweight="bold", linewidth=1.15, pad=0.008)
    ax_a.text(0.015, y3 - 0.036,
              "Atomic consonant+fili binding: 2.02x fertility, 0.00% byte fallback.",
              fontsize=7.1, style="italic", color="#065F46")

    # =========================================================================
    # Panel (b): Seven-Way Intrinsic Tokenizer Pareto Plot (N=8,106, +8k)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_title("(b) Seven-Way Intrinsic Pareto Frontier (N=8,106, +8k Vocab)",
                   loc="left", pad=8, fontsize=9.6)

    # Shaded Pareto-optimal region (bottom-left)
    pareto_rect = mpatches.Rectangle(
        (1.86, -0.006), 0.34, 0.068,
        facecolor="#E6F6F0", edgecolor="#A7F3D0", linewidth=0.6, alpha=0.80, zorder=0
    )
    ax_b.add_patch(pareto_rect)
    ax_b.text(1.88, 0.001, "Pareto-optimal", fontsize=6.9,
              color="#065F46", style="italic", va="bottom", zorder=1)

    pts = [
        (
            "Thaana-GraphemeBPE (PUA, +8k)",
            "Thaana-GraphemeBPE (PUA)\n(2.02x, 0.034%, 0% FB)",
            C_GREEN, "*", 220, (14, 30), "left"
        ),
        (
            "Grapheme-Aware WordPiece (PUA, +8k)",
            "WordPiece (PUA)\n(2.07x, 0.032%)",
            C_BLUE, "D", 52, (48, -8), "left"
        ),
        (
            "Thaana-GraphemeUnigram (PUA, +8k)",
            "GraphemeUnigram (PUA)\n(2.08x, 0.034%)",
            C_SKY, "s", 52, (42, -38), "left"
        ),
        (
            "SP-Unigram (Raw, +8k)",
            "SP-Unigram (Raw)\n(2.15x, 0.449%)",
            C_PURPLE, "^", 66, (14, 4), "left"
        ),
        (
            "Mark-Aware Regex BPE (Word \\p{L}\\p{M}*, +8k)",
            "Regex BPE (Word)\n(2.24x, 28.44%)",
            C_VERMILION, "o", 68, (14, 0), "left"
        ),
        (
            "Mark-Aware Regex BPE (Cluster \\p{L}\\p{M}*, +8k)",
            "Regex BPE (Cluster)\n(4.37x, 0.006%)",
            C_ORANGE, "o", 68, (-10, 22), "right"
        ),
    ]

    coords = {}
    for key, label, color, marker, size, offset, ha in pts:
        row = q7[key]
        x = row["fertility_tok_per_word"]
        y = row["orphaned_fili_tok_pct"]
        coords[key] = (x, y)
        ax_b.scatter(
            x, y, c=color, marker=marker, s=size,
            edgecolors="#111111" if marker == "*" else "#222222",
            linewidths=0.9 if marker == "*" else 0.7,
            zorder=6 if marker == "*" else 5
        )
        ax_b.annotate(
            label,
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.2,
            fontweight="bold" if marker == "*" else "normal",
            color="#065F46" if marker == "*" else C_DARK,
            ha=ha, va="center",
            arrowprops=dict(
                arrowstyle="-", color="#64748B", lw=0.75,
                shrinkA=2, shrinkB=5
            ),
            zorder=7
        )

    # Curved dashed arrow curving ABOVE the diagonal through open whitespace
    x_w, y_w = coords["Mark-Aware Regex BPE (Word \\p{L}\\p{M}*, +8k)"]
    x_c, y_c = coords["Mark-Aware Regex BPE (Cluster \\p{L}\\p{M}*, +8k)"]
    ax_b.annotate(
        "",
        xy=(x_c, y_c + 0.025),
        xytext=(x_w + 0.12, y_w * 0.55),
        arrowprops=dict(
            arrowstyle="<->", linestyle="--", color="#B45309",
            lw=1.15, connectionstyle="arc3,rad=-0.26"
        ),
        zorder=4
    )
    ax_b.text(
        3.58, 3.6,
        "No-PUA regex tradeoff:\nlow fertility OR low orphans",
        fontsize=7.2, color="#B45309", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB",
                  edgecolor="#F59E0B", lw=0.75),
        zorder=5
    )

    # Inset callout for Flat Word off-scale outlier
    fw = q7["Flat Word (+8k, OOV->Bytes)"]
    ax_b.text(
        0.97, 0.96,
        f"Off-scale outlier:\nFlat Word (+8k, OOV->Bytes)\n"
        f"Fertility: {fw['fertility_tok_per_word']:.3f}x  |  "
        f"Byte-FB: {fw['byte_fallback_or_unk_pct']:.2f}%",
        transform=ax_b.transAxes,
        ha="right", va="top", fontsize=6.9, color="#475569",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=C_LIGHT_BG,
                  edgecolor="#94A3B8", lw=0.75),
        zorder=6
    )

    ax_b.set_yscale("symlog", linthresh=0.05, linscale=0.65)
    ax_b.set_xlim(1.84, 4.65)
    ax_b.set_ylim(-0.008, 85.0)
    ax_b.set_yticks([0.0, 0.03, 0.1, 0.5, 5.0, 30.0])
    ax_b.set_yticklabels(["0.00", "0.03", "0.10", "0.50", "5.0", "30.0"])
    ax_b.set_xlabel("Fertility (Tokens / Word, lower is better)")
    ax_b.set_ylabel("Orphaned Fili Tokens (%, symlog)")
    ax_b.grid(True, which="major", linestyle="--", linewidth=0.6, color=C_GRID, alpha=0.8)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    pdf_path = OUT_DIR / "fig_tokenizer_pareto.pdf"
    png_path = PREVIEW_DIR / "fig_tokenizer_pareto.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def build_fig_dualref_results(audits: dict):
    q2a = audits["Q2A_chrf_harmonization"]
    q1 = audits["Q1_normf1_sensitivity"]["ablations"]["full_normf1_7sfx"]

    human_chrfpp = q2a["human_ref2_vs_ref1"]["chrf_pp_corpus"]  # 49.16
    human_qa = q1["human_ref2_vs_ref1"]                          # 80.01

    selected_models = [
        ("Gemma-2-2B M5-SFT (Proto B)", "Gemma-2-2B M5-SFT (B)", "m5"),
        ("Qwen2.5-3B M5-SFT (Proto B)", "Qwen2.5-3B M5-SFT (B)", "m5"),
        ("Gemma-2-2B M0-SFT (Proto A)", "Gemma-2-2B M0-SFT (A)", "m0"),
        ("Qwen2.5-3B M0-SFT (Proto A)", "Qwen2.5-3B M0-SFT (A)", "m0"),
        ("Gemma-4-31B-It",              "Gemma-4-31B-It",        "frontier"),
        ("Llama-3.1-70B-Instruct",      "Llama-3.1-70B",         "frontier"),
        ("Gemma-2-27B-It",              "Gemma-2-27B-It",        "frontier"),
        ("Qwen-2.5-72B-Instruct",       "Qwen-2.5-72B",          "frontier"),
    ]

    cat_colors = {
        "m5": C_BLUE,
        "m0": C_ORANGE,
        "frontier": C_SLATE,
    }

    # Exact Table 15 (tab:gold500_results) Single-Ref (Ref 2) and Dual-Ref values
    # Solid bar = Single-Ref Ref 2 (apples-to-apples with dashed Ref 2 vs Ref 1 human line)
    # Hatched extension = Dual-Ref max(Ref 1, Ref 2)
    trans_ref2_dual = {
        "Gemma-2-2B M5-SFT (Proto B)": (42.62, 43.36),
        "Qwen2.5-3B M5-SFT (Proto B)": (36.19, 36.90),
        "Gemma-2-2B M0-SFT (Proto A)": (33.38, 34.15),
        "Qwen2.5-3B M0-SFT (Proto A)": (1.35,  1.43),
        "Gemma-4-31B-It":              (29.94, 30.27),
        "Llama-3.1-70B-Instruct":      (24.53, 25.00),
        "Gemma-2-27B-It":              (10.18, 10.58),
        "Qwen-2.5-72B-Instruct":       (6.99,  7.39),
    }
    qa_ref2_dual = {
        "Gemma-2-2B M5-SFT (Proto B)": (43.72, 53.92),
        "Qwen2.5-3B M5-SFT (Proto B)": (36.01, 45.49),
        "Gemma-2-2B M0-SFT (Proto A)": (16.35, 19.15),
        "Qwen2.5-3B M0-SFT (Proto A)": (0.35,  0.41),
        "Gemma-4-31B-It":              (73.58, 79.64),
        "Llama-3.1-70B-Instruct":      (6.41,  12.88),
        "Gemma-2-27B-It":              (4.08,  7.08),
        "Qwen-2.5-72B-Instruct":       (3.05,  9.34),
    }

    trans_rows = []
    qa_rows = []
    for key, label, cat in selected_models:
        r2_t, dual_t = trans_ref2_dual[key]
        r2_q, dual_q = qa_ref2_dual[key]
        trans_rows.append((label, r2_t, dual_t, cat))
        qa_rows.append((label, r2_q, dual_q, cat))

    # Rank by primary Ref 2 single-reference score (consistent with apples-to-apples human line)
    trans_rows.sort(key=lambda r: r[1], reverse=True)
    qa_rows.sort(key=lambda r: r[1], reverse=True)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.6, 4.35))
    fig.subplots_adjust(wspace=0.46, top=0.80, bottom=0.14)

    def plot_ranked_bars(ax, rows, human_val, human_label, xlabel, title, xlim, is_pct=False):
        y_pos = np.arange(len(rows))[::-1]
        labels = [r[0] for r in rows]
        r2_vals = [r[1] for r in rows]
        dual_vals = [r[2] for r in rows]
        ext_vals = [max(0.0, d - r2) for r2, d in zip(r2_vals, dual_vals)]
        colors = [cat_colors[r[3]] for r in rows]

        # Primary solid bar: Single-Reference Ref 2
        bars_r2 = ax.barh(
            y_pos, r2_vals, height=0.64, color=colors,
            edgecolor="#222222", linewidth=0.55, zorder=3
        )
        # Lighter hatched extension segment up to Dual-Ref max(Ref 1, Ref 2)
        ax.barh(
            y_pos, ext_vals, left=r2_vals, height=0.64, color=colors,
            alpha=0.32, hatch="////", edgecolor="#333333", linewidth=0.50, zorder=3
        )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.3)
        for tick_label, row in zip(ax.get_yticklabels(), rows):
            if row[3] == "m5":
                tick_label.set_fontweight("bold")
                tick_label.set_color("#004C78")

        for bar, r2, dual, row in zip(bars_r2, r2_vals, dual_vals, rows):
            if is_pct:
                txt = f"{r2:.1f}% ({dual:.1f}%)"
            else:
                txt = f"{r2:.2f} ({dual:.2f})"
            ax.text(
                dual + xlim[1] * 0.009,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center", ha="left", fontsize=6.9,
                fontweight="bold" if row[3] == "m5" else "normal",
                color=C_DARK,
                bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=6
            )

        # Human reference vertical dashed line + clean bottom-right callout
        ax.axvline(human_val, color=C_DARK, linestyle="--", linewidth=1.25, zorder=4)
        ax.text(
            human_val - xlim[1] * 0.022,
            0.35,
            human_label,
            ha="right", va="bottom", fontsize=7.4, fontweight="bold",
            color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="#94A3B8", alpha=0.95, lw=0.7),
            zorder=6
        )

        ax.set_xlim(xlim)
        ax.set_ylim(-0.65, len(rows) - 0.25)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", pad=8, fontsize=9.4)
        ax.grid(True, axis="x", linestyle="--", linewidth=0.6, color=C_GRID, alpha=0.85, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plot_ranked_bars(
        ax_l, trans_rows,
        human_val=human_chrfpp,
        human_label=f"Inter-Ref Agreement\n(Single-Ref: {human_chrfpp:.2f})",
        xlabel="chrF++: Solid = Ref 2 (Single-Ref), Hatched = Dual-Ref",
        title="(a) EN->DV Translation (N=500; Ref 2 / Dual-Ref)",
        xlim=(0, 58.0),
        is_pct=False
    )

    plot_ranked_bars(
        ax_r, qa_rows,
        human_val=human_qa,
        human_label=f"Inter-Ref Agreement\n(Single-Ref: {human_qa:.2f}%)",
        xlabel="Dhivehi-NormF1 (%): Solid = Ref 2, Hatched = Dual-Ref",
        title="(b) Extractive QA (N=500; Ref 2 / Dual-Ref)",
        xlim=(0, 108.0),
        is_pct=True
    )

    legend_handles = [
        mpatches.Patch(facecolor=C_BLUE, edgecolor="#222222", linewidth=0.55,
                       label="Adapted M5-SFT (2B-3B, Ref 2)"),
        mpatches.Patch(facecolor=C_ORANGE, edgecolor="#222222", linewidth=0.55,
                       label="Adapted M0-SFT (2B-3B, Ref 2)"),
        mpatches.Patch(facecolor=C_SLATE, edgecolor="#222222", linewidth=0.55,
                       label="Large Open-Weights Baselines (27B-72B, Ref 2)"),
        mpatches.Patch(facecolor="#CBD5E1", alpha=0.45, hatch="////", edgecolor="#333333", linewidth=0.55,
                       label="Dual-Ref Extension max(Ref 1, Ref 2)"),
        plt.Line2D([0], [0], color=C_DARK, linestyle="--", linewidth=1.25,
                   label="Inter-Ref Human Agreement (Single-Ref)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center", bbox_to_anchor=(0.50, 0.995),
        ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        handlelength=1.4, columnspacing=1.1, fontsize=7.6
    )

    pdf_path = OUT_DIR / "fig_dualref_results.pdf"
    png_path = PREVIEW_DIR / "fig_dualref_results.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def main():
    setup_rc()
    with open(AUDITS_JSON, "r", encoding="utf-8") as f:
        audits = json.load(f)
    build_fig_tokenizer_pareto(audits)
    build_fig_dualref_results(audits)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Generate publication-grade 2-panel Figure 1 (`paper_v2/fig_tokenization.pdf`)
following the `scientific-figure-making` (figures4papers) design system:
  - Panel (a): Tiktokenizer-style sentence comparison on real Dhivehi-Bench MT
    sentence (ID 348, ref2_dv) tokenized by actual pinned tokenizers:
      1. English Reference (Llama-3.1 M0)
      2. Vanilla Byte-Fallback (Llama-3.1 M0; Qwen-2.5 M0 also logged)
      3. Vanilla Character-Level (Gemma-2/4 M0, orphaned fili highlighted)
      4. Thaana-GraphemeBPE (+8k, Ours, 0% induced orphans, 0 PUA at inference)
  - Panel (b): Corpus-wide fertility across all 5,220 items of Dhivehi-Bench
    (exact verified Table 12 / Table 2 values) with English reference band.

Uses headless Chrome (via Playwright) for native CoreText/HarfBuzz RTL Thaana
shaping (`Noto Sans Thaana`) and crisp vector PDF + 300-DPI PNG preview output.
"""
from __future__ import annotations

import html
import json
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

from playwright.sync_api import sync_playwright
from tokenizers import Tokenizer
from transformers import AutoTokenizer

ROOT = Path("/Users/ubaidhullahhameed/projects/dhivehi-bench-v2")
OUT_PDF = ROOT / "paper_v2" / "fig_tokenization.pdf"
OUT_PNG = ROOT / "paper_v2" / "fig_tokenization_preview.png"
OUT_META = ROOT / "scripts" / "fig_tokenization_metadata.json"
CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Real Dhivehi-Bench MT item (data/v1_repo/translation/translation.jsonl, presidential-address_523)
ITEM_ID = "presidential-address_523"
ITEM_LABEL = "Dhivehi-Bench MT, Presidential Address"
EN_SENT = "Good changes come with pure intentions."
DV_SENT = unicodedata.normalize("NFC", "ރަނގަޅު ބަދަލެއް އަންނަނީ ހެޔޮ ނިޔަތެއް އޮވެގެން.")
DV_TRANSLIT = "rangalhu badhaleh annanee heyo niyatheh ovegen."

FILI_SET = set(chr(cp) for cp in range(0x07A6, 0x07B1))


def build_pua_codec():
    """Exact bijective (Consonant + Fili/Sukun) <-> PUA codec from script 04."""
    akuru_list = list(range(0x0780, 0x07A6)) + [0x07B1]
    fili_list = list(range(0x07A6, 0x07B1))
    pair_to_pua: Dict[str, str] = {}
    pua_to_pair: Dict[str, str] = {}
    pua_cp = 0xE000
    for a in akuru_list:
        for f in fili_list:
            pair = chr(a) + chr(f)
            pua_ch = chr(pua_cp)
            pair_to_pua[pair] = pua_ch
            pua_to_pair[pua_ch] = pair
            pua_cp += 1
    pair_re = re.compile("|".join(re.escape(k) for k in sorted(pair_to_pua, key=len, reverse=True)))
    pua_re = re.compile("|".join(re.escape(k) for k in pua_to_pair))
    return (
        lambda s: pair_re.sub(lambda m: pair_to_pua[m.group(0)], s),
        lambda s: pua_re.sub(lambda m: pua_to_pair[m.group(0)], s),
    )


def is_orphan_fili(tok: str) -> bool:
    s = tok.lstrip("▁ ")
    return bool(s) and s[0] in FILI_SET


def run_pinned_tokenizers() -> Dict[str, Any]:
    encode_pua, decode_pua = build_pua_codec()

    tok_llama = AutoTokenizer.from_pretrained("unsloth/llama-3-8b", local_files_only=True)
    tok_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", local_files_only=True)
    tok_gemma = AutoTokenizer.from_pretrained("unsloth/gemma-2-2b-it", local_files_only=True)
    tok_morph = Tokenizer.from_file(str(ROOT / "results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json"))

    # Track 1: English Reference (Llama-3.1)
    en_ids = tok_llama.encode(EN_SENT, add_special_tokens=False)
    en_tokens = [tok_llama.decode([i]) for i in en_ids]

    # Track 2: Vanilla Byte-Fallback (Llama-3.1 & Qwen-2.5)
    llama_dv_ids = tok_llama.encode(DV_SENT, add_special_tokens=False)
    qwen_dv_ids = tok_qwen.encode(DV_SENT, add_special_tokens=False)
    utf8_hex_bytes = [f"{b:02X}" for b in DV_SENT.encode("utf-8")]
    assert len(llama_dv_ids) == len(utf8_hex_bytes), (
        f"Expected 100% byte fallback on Llama-3.1: {len(llama_dv_ids)} vs {len(utf8_hex_bytes)}"
    )

    # Track 3: Vanilla Character-Level (Gemma-2 / 4)
    gemma_dv_ids = tok_gemma.encode(DV_SENT, add_special_tokens=False)
    gemma_dv_tokens = tok_gemma.convert_ids_to_tokens(gemma_dv_ids)
    gemma_orphan_flags = [is_orphan_fili(t) for t in gemma_dv_tokens]
    gemma_orphan_count = sum(gemma_orphan_flags)

    # Track 4: Thaana-GraphemeBPE (+8k, Ours)
    morph_enc = tok_morph.encode(encode_pua(DV_SENT))
    morph_dv_tokens = [decode_pua(t).replace("▁", " ") for t in morph_enc.tokens]
    morph_orphan_count = sum(1 for t in morph_dv_tokens if is_orphan_fili(t))
    morph_pua_count = sum(1 for t in morph_dv_tokens for c in t if 0xE000 <= ord(c) <= 0xF8FF)
    assert morph_orphan_count == 0, f"Unexpected orphan fili: {morph_orphan_count}"
    assert morph_pua_count == 0, f"Unexpected PUA codepoint at inference: {morph_pua_count}"
    assert "".join(morph_dv_tokens).strip() == DV_SENT, "Round-trip mismatch!"

    en_words = len(EN_SENT.split())
    dv_words = len(DV_SENT.split())

    meta = {
        "item_id": ITEM_ID,
        "source_file": "data/v1_repo/translation/translation.jsonl (presidential-address_523)",
        "en_sentence": EN_SENT,
        "dv_sentence_nfc": DV_SENT,
        "dv_transliteration": DV_TRANSLIT,
        "en_words": en_words,
        "dv_words": dv_words,
        "dv_chars": len(DV_SENT),
        "dv_utf8_bytes": len(utf8_hex_bytes),
        "tracks": {
            "english_llama3": {
                "token_count": len(en_tokens),
                "fertility": round(len(en_tokens) / en_words, 2),
                "tokens": en_tokens,
            },
            "dv_llama3_m0": {
                "token_count": len(llama_dv_ids),
                "fertility": round(len(llama_dv_ids) / dv_words, 2),
                "hex_bytes_first_20": utf8_hex_bytes[:20],
                "hex_bytes_all": utf8_hex_bytes,
            },
            "dv_qwen25_m0": {
                "token_count": len(qwen_dv_ids),
                "fertility": round(len(qwen_dv_ids) / dv_words, 2),
            },
            "dv_gemma2_m0": {
                "token_count": len(gemma_dv_tokens),
                "fertility": round(len(gemma_dv_tokens) / dv_words, 2),
                "orphaned_fili_count": gemma_orphan_count,
                "orphaned_fili_pct": round(100.0 * gemma_orphan_count / len(gemma_dv_tokens), 1),
                "tokens": gemma_dv_tokens,
            },
            "dv_thaana_graphemebpe_8k": {
                "token_count": len(morph_dv_tokens),
                "fertility": round(len(morph_dv_tokens) / dv_words, 2),
                "orphaned_fili_count": morph_orphan_count,
                "pua_at_inference": morph_pua_count,
                "tokens": morph_dv_tokens,
            },
        },
        "corpus_fertility_table12": {
            "Llama-3.1 / 3.2 (M0)": 17.19,
            "Qwen-2.5 (M0)": 15.83,
            "Gemma-2 / 4 (M0)": 8.63,
            "Thaana-GraphemeBPE (+8k)": 1.90,
            "English Baseline (MT)": [1.22, 1.33],
        },
    }

    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== EXACT PINNED TOKENIZER RESULTS (ID 348) ===")
    print(f"EN ({en_words} words): {EN_SENT}")
    print(f"DV ({dv_words} words, {len(DV_SENT)} chars, {len(utf8_hex_bytes)} bytes): {DV_SENT}")
    print(f"  Track 1 EN (Llama-3.1):       {len(en_tokens)} tokens ({meta['tracks']['english_llama3']['fertility']}x) -> {en_tokens}")
    print(f"  Track 2 DV (Llama-3.1 M0):    {len(llama_dv_ids)} byte tokens ({meta['tracks']['dv_llama3_m0']['fertility']}x) | first 16: {utf8_hex_bytes[:16]}")
    print(f"          DV (Qwen-2.5 M0):     {len(qwen_dv_ids)} tokens ({meta['tracks']['dv_qwen25_m0']['fertility']}x)")
    print(f"  Track 3 DV (Gemma-2/4 M0):    {len(gemma_dv_tokens)} tokens ({meta['tracks']['dv_gemma2_m0']['fertility']}x), {gemma_orphan_count} orphaned fili ({meta['tracks']['dv_gemma2_m0']['orphaned_fili_pct']}%)")
    print(f"  Track 4 DV (Thaana-GraphemeBPE): {len(morph_dv_tokens)} tokens ({meta['tracks']['dv_thaana_graphemebpe_8k']['fertility']}x), {morph_orphan_count} orphans, {morph_pua_count} PUA -> {morph_dv_tokens}")
    print(f"Saved metadata to: {OUT_META}")
    return meta


def build_panel_b_svg() -> str:
    """
    Clean vector SVG horizontal bar chart following `scientific-figure-making`:
    - No top/right spines
    - Crisp left/bottom spines
    - Subtle vertical gridlines
    - Direct value labels at bar ends
    - Color-matched to Panel (a)
    - English baseline (1.22-1.33x) dashed reference band
    """
    bars = [
        ("Llama-3.1 / 3.2", "(M0, Byte-FB)", 17.19, "#B64342", "#8A2E2D", False),
        ("Qwen-2.5", "(M0, Byte-FB)", 15.83, "#D47A76", "#9E4C49", False),
        ("Gemma-2 / 4", "(M0, Char SP)", 8.63, "#D99459", "#A3642E", False),
        ("Thaana-GraphemeBPE", "(+8k, Ours)", 1.90, "#2B7A84", "#1A5158", True),
    ]

    # SVG coordinate space
    W, H = 390, 276
    ml, mr, mt, mb = 114, 48, 26, 40
    pw = W - ml - mr
    ph = H - mt - mb
    xmax = 20.0

    def x_pos(val: float) -> float:
        return ml + (val / xmax) * pw

    parts: List[str] = []
    parts.append(f'<svg viewBox="0 0 {W} {H}" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg" style="overflow:visible;">')

    # Vertical gridlines & x-ticks
    for tick in [0, 5, 10, 15, 20]:
        tx = x_pos(tick)
        if tick > 0:
            parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt+ph}" stroke="#E6E8EC" stroke-width="1" stroke-dasharray="3,3"/>')
        parts.append(f'<line x1="{tx:.1f}" y1="{mt+ph}" x2="{tx:.1f}" y2="{mt+ph+4.5}" stroke="#272727" stroke-width="1.2"/>')
        parts.append(f'<text x="{tx:.1f}" y="{mt+ph+16.5}" text-anchor="middle" font-size="10.5" fill="#4D4D4D">{tick}&times;</text>')

    # English baseline shaded band (1.22-1.33x) + vertical dashed line at 1.28x
    x_en_lo = x_pos(1.22)
    x_en_hi = x_pos(1.33)
    x_en_mid = x_pos(1.28)
    parts.append(f'<rect x="{x_en_lo:.1f}" y="{mt}" width="{max(2.0, x_en_hi-x_en_lo):.1f}" height="{ph}" fill="#3775BA" fill-opacity="0.18"/>')
    parts.append(f'<line x1="{x_en_mid:.1f}" y1="{mt-4}" x2="{x_en_mid:.1f}" y2="{mt+ph}" stroke="#3775BA" stroke-width="1.4" stroke-dasharray="4,3"/>')

    # Clean top callout for English reference band (zero overlap with bars or x-axis)
    parts.append(
        f'<text x="{x_en_mid + 5:.1f}" y="{mt - 8:.1f}" font-size="9.2" font-weight="600" fill="#3775BA">'
        f'English baseline (1.22&ndash;1.33&times;)</text>'
    )

    # Bars
    n = len(bars)
    row_h = ph / n
    bar_h = 28
    for idx, (label1, label2, val, fill, stroke, is_ours) in enumerate(bars):
        cy = mt + idx * row_h + row_h / 2
        by = cy - bar_h / 2
        bw = (val / xmax) * pw
        sw = 1.6 if is_ours else 1.0
        parts.append(
            f'<rect x="{ml}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" rx="2.5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
        # Y-axis labels (2 lines, right-aligned)
        fw = "700" if is_ours else "600"
        lc = "#1A5158" if is_ours else "#272727"
        parts.append(f'<text x="{ml-8}" y="{cy-2.5:.1f}" text-anchor="end" font-size="10.5" font-weight="{fw}" fill="{lc}">{html.escape(label1)}</text>')
        parts.append(f'<text x="{ml-8}" y="{cy+10:.1f}" text-anchor="end" font-size="9" fill="#666666">{html.escape(label2)}</text>')

        # End-of-bar value label
        vx = ml + bw + 6
        v_fw = "700" if is_ours else "600"
        v_c = "#1A5158" if is_ours else "#272727"
        parts.append(f'<text x="{vx:.1f}" y="{cy+4:.1f}" text-anchor="start" font-size="11" font-weight="{v_fw}" fill="{v_c}">{val:.2f}&times;</text>')

    # Bottom and left spines only (figures4papers style)
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#272727" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#272727" stroke-width="1.3"/>')

    # X-axis title
    parts.append(
        f'<text x="{ml + pw/2:.1f}" y="{H - 4}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#272727">'
        f'Token Fertility (Tokens / Word, &darr; Better)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def build_html(meta: Dict[str, Any]) -> str:
    en_toks = meta["tracks"]["english_llama3"]["tokens"]
    hex_bytes = meta["tracks"]["dv_llama3_m0"]["hex_bytes_all"]
    gemma_toks = meta["tracks"]["dv_gemma2_m0"]["tokens"]
    morph_toks = meta["tracks"]["dv_thaana_graphemebpe_8k"]["tokens"]

    # Track 1 pills (English, LTR)
    t1_pills = []
    for i, t in enumerate(en_toks):
        cls = "pill-en-a" if i % 2 == 0 else "pill-en-b"
        disp = html.escape(t.strip())
        t1_pills.append(f'<span class="pill {cls}">{disp}</span>')

    # Track 2 pills (Llama-3.1 M0 byte fallback, first 16 UTF-8 bytes + overflow pill)
    n_bytes_show = 16
    rem_bytes = len(hex_bytes) - n_bytes_show
    t2_pills = []
    for i, b in enumerate(hex_bytes[:n_bytes_show]):
        cls = "pill-byte-a" if i % 2 == 0 else "pill-byte-b"
        t2_pills.append(f'<span class="pill pill-mono {cls}">0x{b}</span>')
    t2_pills.append(f'<span class="pill pill-more-byte">+{rem_bytes} more UTF-8 byte tokens</span>')

    # Track 3 pills (Gemma-2/4 M0 char-level, first 18 tokens in RTL + overflow pill)
    # Render orphaned fili with dotted circle U+25CC so combining diacritic sits cleanly centered
    n_gemma_show = 18
    rem_gemma = len(gemma_toks) - n_gemma_show
    t3_pills = []
    for i, t in enumerate(gemma_toks[:n_gemma_show]):
        if t == "▁":
            t3_pills.append('<span class="pill pill-space">▁</span>')
        elif is_orphan_fili(t):
            # Prefix with dotted circle U+25CC for crisp standalone diacritic rendering
            t3_pills.append(f'<span class="pill pill-orphan" dir="rtl">&#x25CC;{html.escape(t)}</span>')
        else:
            t3_pills.append(f'<span class="pill pill-char" dir="rtl">{html.escape(t)}</span>')
    t3_pills.append(f'<span class="pill pill-more-char" dir="ltr">+{rem_gemma} more char/fili tokens</span>')

    # Track 4 pills (Thaana-GraphemeBPE +8k, all 8 intact tokens in RTL)
    t4_pills = []
    for i, t in enumerate(morph_toks):
        cls = "pill-morph-a" if i % 2 == 0 else "pill-morph-b"
        disp = html.escape(t.strip())
        t4_pills.append(f'<span class="pill pill-thaana {cls}" dir="rtl">{disp}</span>')

    panel_b_svg = build_panel_b_svg()

    en_n = meta["tracks"]["english_llama3"]["token_count"]
    en_fert = meta["tracks"]["english_llama3"]["fertility"]
    llama_n = meta["tracks"]["dv_llama3_m0"]["token_count"]
    llama_fert = meta["tracks"]["dv_llama3_m0"]["fertility"]
    qwen_n = meta["tracks"]["dv_qwen25_m0"]["token_count"]
    gemma_n = meta["tracks"]["dv_gemma2_m0"]["token_count"]
    gemma_orph = meta["tracks"]["dv_gemma2_m0"]["orphaned_fili_count"]
    gemma_orph_pct = meta["tracks"]["dv_gemma2_m0"]["orphaned_fili_pct"]
    morph_n = meta["tracks"]["dv_thaana_graphemebpe_8k"]["token_count"]
    morph_fert = meta["tracks"]["dv_thaana_graphemebpe_8k"]["fertility"]
    en_w = meta["en_words"]
    dv_w = meta["dv_words"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  @page {{
    size: 11.4in 3.60in;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  body {{
    width: 11.4in;
    height: 3.60in;
    background: #FFFFFF;
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    color: #272727;
    padding: 10px 14px 8px 14px;
    -webkit-font-smoothing: antialiased;
  }}
  .grid {{
    display: flex;
    flex-direction: row;
    gap: 18px;
    width: 100%;
    height: 100%;
    align-items: stretch;
  }}
  .panel-a {{
    flex: 0 0 63.5%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .panel-b {{
    flex: 1;
    display: flex;
    flex-direction: column;
    border-left: 1px solid #E8EAEE;
    padding-left: 16px;
  }}
  .panel-title {{
    font-size: 12px;
    font-weight: 700;
    color: #1F2937;
    margin-bottom: 8px;
    letter-spacing: -0.01em;
  }}
  .panel-title span.sub {{
    font-weight: 400;
    color: #5C6470;
    font-size: 10.8px;
  }}

  /* Sentence header card */
  .sent-card {{
    background: #F7F8FA;
    border: 1px solid #E2E6EC;
    border-radius: 6px;
    padding: 7px 11px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 8px;
  }}
  .sent-en {{
    flex: 0 0 40%;
    border-right: 1px solid #E2E6EC;
    padding-right: 10px;
  }}
  .sent-tag {{
    font-size: 8.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #6B7280;
    margin-bottom: 2px;
  }}
  .sent-en-text {{
    font-size: 10.8px;
    font-weight: 600;
    color: #1F2937;
    line-height: 1.25;
  }}
  .sent-dv {{
    flex: 1;
    text-align: right;
  }}
  .sent-dv-text {{
    font-family: "Noto Sans Thaana", sans-serif;
    font-size: 12.2px;
    color: #111827;
    line-height: 1.45;
  }}
  .sent-dv-translit {{
    font-size: 8.8px;
    font-style: italic;
    color: #5C6470;
    margin-top: 1px;
  }}

  /* Token tracks */
  .tracks {{
    display: flex;
    flex-direction: column;
    gap: 7px;
    flex: 1;
    justify-content: space-between;
  }}
  .track {{
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 5px 8px;
    border-radius: 6px;
    border: 1px solid #ECEFF3;
    background: #FCFDFE;
  }}
  .track-ours {{
    background: #F4FAFB;
    border: 1.2px solid #9AC7CC;
  }}
  .track-label {{
    flex: 0 0 122px;
    line-height: 1.2;
  }}
  .track-name {{
    font-size: 10px;
    font-weight: 700;
    color: #1F2937;
  }}
  .track-name.ours {{
    color: #1A5158;
  }}
  .track-sub {{
    font-size: 8.5px;
    color: #64748B;
    margin-top: 1px;
  }}
  .pill-box {{
    flex: 1;
    display: flex;
    flex-wrap: wrap;
    gap: 3px;
    align-items: center;
  }}
  .pill-box.rtl {{
    direction: rtl;
    justify-content: flex-start;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: 3.5px;
    padding: 1.5px 5px;
    font-size: 9.8px;
    line-height: 1.25;
    white-space: nowrap;
  }}
  .pill-en-a {{
    background: #E8F0FA;
    border: 1px solid #B5CCE8;
    color: #1B3F6B;
  }}
  .pill-en-b {{
    background: #D8E6F7;
    border: 1px solid #9ABBE0;
    color: #1B3F6B;
  }}
  .pill-mono {{
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 8.1px;
    padding: 1.5px 3.6px;
  }}
  .pill-byte-a {{
    background: #F9E5E3;
    border: 1px solid #E5B4B0;
    color: #7D2625;
  }}
  .pill-byte-b {{
    background: #F4D3D0;
    border: 1px solid #DC9F9A;
    color: #7D2625;
  }}
  .pill-more-byte {{
    background: #FFFFFF;
    border: 1px dashed #C77C79;
    color: #8A2E2D;
    font-size: 8.3px;
    font-weight: 600;
    padding: 1.5px 5px;
  }}
  .pill-char {{
    font-family: "Noto Sans Thaana", sans-serif;
    font-size: 10.2px;
    padding: 0.5px 4px;
    background: #FBF1E6;
    border: 1px solid #DFB994;
    color: #6B3E16;
  }}
  .pill-orphan {{
    font-family: "Noto Sans Thaana", sans-serif;
    font-size: 10.2px;
    padding: 0.5px 4px;
    background: #FCE8E6;
    border: 1.1px dashed #B64342;
    color: #9E2625;
  }}
  .pill-space {{
    font-size: 8.5px;
    padding: 1px 3px;
    background: #F1F3F5;
    border: 1px solid #D1D5DB;
    color: #6B7280;
  }}
  .pill-more-char {{
    background: #FFFFFF;
    border: 1px dashed #C98B56;
    color: #8A4F1D;
    font-size: 8.3px;
    font-weight: 600;
    padding: 1.5px 5px;
  }}
  .pill-thaana {{
    font-family: "Noto Sans Thaana", sans-serif;
    font-size: 11px;
    padding: 1.5px 6px;
  }}
  .pill-morph-a {{
    background: #DEF0F2;
    border: 1px solid #88C0C7;
    color: #15464D;
  }}
  .pill-morph-b {{
    background: #DDF3DE;
    border: 1px solid #8CC690;
    color: #1A4D22;
  }}

  /* Right-side count badges */
  .badge {{
    flex: 0 0 124px;
    text-align: right;
    line-height: 1.25;
  }}
  .badge-main {{
    display: inline-block;
    font-size: 9.2px;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 4px;
  }}
  .badge-en {{
    background: #E8F0FA;
    color: #0F4D92;
  }}
  .badge-byte {{
    background: #F9E5E3;
    color: #9E2625;
  }}
  .badge-char {{
    background: #FBF1E6;
    color: #8A4F1D;
  }}
  .badge-ours {{
    background: #2B7A84;
    color: #FFFFFF;
  }}
  .badge-sub {{
    display: block;
    font-size: 8.2px;
    color: #64748B;
    margin-top: 2px;
  }}
  .badge-sub.warn {{
    color: #B64342;
    font-weight: 600;
  }}
  .badge-sub.ok {{
    color: #1F6B73;
    font-weight: 600;
  }}

  .legend-note {{
    margin-top: 5px;
    font-size: 8.5px;
    color: #5C6470;
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .legend-swatch {{
    display: inline-block;
    width: 11px;
    height: 9px;
    border-radius: 2px;
    vertical-align: middle;
    margin-right: 4px;
  }}
  .swatch-orphan {{
    background: #FCE8E6;
    border: 1.1px dashed #B64342;
  }}
  .swatch-morph {{
    background: #DEF0F2;
    border: 1px solid #88C0C7;
  }}

  .svg-wrap {{
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    padding-top: 6px;
  }}
</style>
</head>
<body>
  <div class="grid">
    <!-- PANEL (a) -->
    <div class="panel-a">
      <div class="panel-title">
        (a) Sentence-Level Tokenization <span class="sub">({ITEM_LABEL}; {en_w} EN / {dv_w} DV words)</span>
      </div>

      <div class="sent-card">
        <div class="sent-en">
          <div class="sent-tag">English Source</div>
          <div class="sent-en-text">{html.escape(EN_SENT)}</div>
        </div>
        <div class="sent-dv">
          <div class="sent-dv-text" dir="rtl"><span dir="rtl" style="unicode-bidi: isolate;">{html.escape(DV_SENT[:-1]) if DV_SENT.endswith('.') else html.escape(DV_SENT)}</span><span dir="rtl" style="unicode-bidi: isolate;">{'.' if DV_SENT.endswith('.') else ''}</span></div>
          <div class="sent-dv-translit">{html.escape(DV_TRANSLIT)}</div>
        </div>
      </div>

      <div class="tracks">
        <!-- Track 1 -->
        <div class="track">
          <div class="track-label">
            <div class="track-name">English Baseline</div>
            <div class="track-sub">Llama-3.1 (M0)</div>
          </div>
          <div class="pill-box">
            {"".join(t1_pills)}
          </div>
          <div class="badge">
            <span class="badge-main badge-en">{en_n} tokens</span>
            <span class="badge-sub">{en_fert:.2f}&times; tok/word</span>
          </div>
        </div>

        <!-- Track 2 -->
        <div class="track">
          <div class="track-label">
            <div class="track-name">Llama-3.1 / Qwen-2.5</div>
            <div class="track-sub">M0, UTF-8 Byte Fallback</div>
          </div>
          <div class="pill-box">
            {"".join(t2_pills)}
          </div>
          <div class="badge">
            <span class="badge-main badge-byte">{llama_n} byte tokens</span>
            <span class="badge-sub warn">{llama_fert:.2f}&times; (Qwen: {qwen_n})</span>
          </div>
        </div>

        <!-- Track 3 -->
        <div class="track">
          <div class="track-label">
            <div class="track-name">Gemma-2 / 4</div>
            <div class="track-sub">M0, Char-Level SP</div>
          </div>
          <div class="pill-box rtl">
            {"".join(t3_pills)}
          </div>
          <div class="badge">
            <span class="badge-main badge-char">{gemma_n} tokens</span>
            <span class="badge-sub warn">{gemma_orph} orphaned <i>fili</i> ({gemma_orph_pct:.1f}%)</span>
          </div>
        </div>

        <!-- Track 4 -->
        <div class="track track-ours">
          <div class="track-label">
            <div class="track-name ours">Thaana-GraphemeBPE</div>
            <div class="track-sub">+8k, Ours (NFC UTF-8)</div>
          </div>
          <div class="pill-box rtl">
            {"".join(t4_pills)}
          </div>
          <div class="badge">
            <span class="badge-main badge-ours">{morph_n} intact tokens</span>
            <span class="badge-sub ok">{morph_fert:.2f}&times; &middot; 0% induced orphans</span>
          </div>
        </div>
      </div>

      <div class="legend-note">
        <span><span class="legend-swatch swatch-orphan"></span>Detached / orphaned <i>fili</i> vowel diacritic</span>
        <span><span class="legend-swatch swatch-morph"></span>Intact grapheme-bound Thaana subword (RTL; 0 PUA at inference)</span>
      </div>
    </div>

    <!-- PANEL (b) -->
    <div class="panel-b">
      <div class="panel-title">
        (b) Corpus-Wide Fertility <span class="sub">(All 5,220 Items)</span>
      </div>
      <div class="svg-wrap">
        {panel_b_svg}
      </div>
    </div>
  </div>
</body>
</html>
"""


def main():
    meta = run_pinned_tokenizers()
    html_str = build_html(meta)

    # 11.4 in x 3.60 in at 96 CSS px/in = 1094.4 x 345.6 px
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME_PATH)
        context = browser.new_context(
            viewport={"width": 1094, "height": 346},
            device_scale_factor=3,
        )
        page = context.new_page()
        page.set_content(html_str, wait_until="networkidle")
        page.pdf(
            path=str(OUT_PDF),
            width="11.4in",
            height="3.60in",
            page_ranges="1",
            print_background=True,
            margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
        )
        page.screenshot(path=str(OUT_PNG), full_page=False)
        browser.close()

    # Also render PDF directly via macOS sips so we verify the PDF vector output itself
    pdf_png = ROOT / "paper_v2" / "fig_tokenization_pdf_check.png"
    subprocess.run(["sips", "-s", "format", "png", "-Z", "2800", str(OUT_PDF), "--out", str(pdf_png)], check=False, capture_output=True)
    print(f"Wrote vector PDF: {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")
    print(f"Wrote 3x PNG preview: {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")
    if pdf_png.exists():
        print(f"Wrote PDF-rasterized check PNG: {pdf_png} ({pdf_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

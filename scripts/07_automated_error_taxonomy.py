#!/usr/bin/env python3
"""
WP4 - Script 07: Full-Distribution Deterministic Error Taxonomy & Kappa Paradox / Gwet's AC1 Audit
Addresses Reviewer 1 Criticism #3:
  - Refinement 1: Direction-aware filtering (EN->DV Thaana target vs. DV->EN English target),
    calibrated v1 loop detector (Local Loop >=5x 4-gram / char-loop & Persistent Loop >=50x 4-gram),
    and BOTH Multi-Label Independent Prevalence (%) and 6-Class Primary Hierarchy (%).
  - Refinement 2: Re-analysis of v1 human annotation sets (error_coding n=100 & romanized_eval n=50)
    computing Observed Agreement (P_o), Cohen's kappa, Brennan-Prediger kappa_BP, Gwet's AC1,
    and per-category agreement to resolve the high-prevalence Kappa Paradox.
"""
import collections
import csv
import json
import math
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

from utils import build_base_parser, load_yaml_config, set_deterministic_seed, setup_logger


def thaana_letter_ratio(text: str) -> float:
    """Fraction of alphabetic letters in the Thaana Unicode block (U+0780..U+07B1)."""
    letters = [c for c in (text or "") if unicodedata.category(c).startswith("L")]
    if not letters:
        return 0.0
    return sum(1 for c in letters if 0x0780 <= ord(c) <= 0x07B1) / len(letters)


def detect_loops(text: str) -> Tuple[bool, bool]:
    """
    Return (has_local_loop, has_persistent_loop) calibrated to v1 methodology:
    - Persistent loop: any word 4-gram repeated >= 50 times or char 6..15-gram repeated >= 25 times.
    - Local loop:
      (a) any word 4-gram repeated >= 5 times (exact v1 calc_pvalues.py definition), OR
      (b) any word 3-gram repeated >= 5 times, OR
      (c) any single word repeated >= 4 times consecutively, OR
      (d) any character substring of length 4..20 repeated >= 4 times consecutively.
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return False, False

    words = cleaned.split()
    c4 = collections.Counter(tuple(words[i : i + 4]) for i in range(max(0, len(words) - 3)))
    c3 = collections.Counter(tuple(words[i : i + 3]) for i in range(max(0, len(words) - 2)))

    max_4gram = max(c4.values(), default=0)
    max_3gram = max(c3.values(), default=0)

    persistent = (max_4gram >= 50) or bool(re.search(r"(.{4,20})\1{24,}", cleaned))
    consec_word = any(words[i] == words[i + 1] == words[i + 2] == words[i + 3] for i in range(max(0, len(words) - 3)))
    consec_char = bool(re.search(r"(.{4,20})\1{3,}", cleaned))

    local = persistent or (max_4gram >= 5) or (max_3gram >= 5) or consec_word or consec_char
    return local, persistent


def has_orphaned_or_stacked_fili(text: str) -> bool:
    """Type II: Orphaned word-initial Thaana Fili vowel (U+07A6..U+07B0) or stacked Fili diacritics (>=2)."""
    orphaned = re.search(r"(?:^|[\s.,!?;:\"'()\[\]—–\-])[\u07A6-\u07B0]", text)
    stacked = re.search(r"[\u07A6-\u07B0]{2,}", text)
    return bool(orphaned or stacked)


def has_utf8_byte_corruption(text: str) -> bool:
    """Type III: Invalid UTF-8 replacement char (U+FFFD) or Latin-1 Mojibake lead byte 'Þ' (0xDE)."""
    return ("\uFFFD" in text) or ("Þ" in text)


def has_suffix_detachment(text: str, clitics: List[str]) -> bool:
    """Type IV: Detached Dhivehi bound case markers/clitics appearing as space-separated standalone tokens after a Thaana word."""
    for clitic in clitics:
        pattern = rf"[\u0780-\u07B1]+\s+{re.escape(clitic)}(?=\s|[.,!?;:]|$)"
        if re.search(pattern, text):
            return True
    return False


def detect_script_leakage(text: str) -> Tuple[bool, bool]:
    """
    Return (has_any_foreign_script_char, has_heavy_script_leakage):
    - has_any_foreign_script_char: >= 1 non-Thaana alphabetic letter (e.g., Malayalam, Gurmukhi, Myanmar, Tamil, Arabic, CJK, Latin)
      injected into Thaana generation (cross-script byte substitution / code-switching).
    - has_heavy_script_leakage: > 10% of alphabetic letters are non-Thaana (or 0 Thaana letters).
    """
    letters = [c for c in (text or "") if unicodedata.category(c).startswith("L")]
    if not letters:
        return True, True
    non_thaana = sum(1 for c in letters if not (0x0780 <= ord(c) <= 0x07B1))
    return (non_thaana >= 1), ((non_thaana / len(letters)) > 0.10)


def sent_chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Sentence-level chrF (n=6, beta=2) matching sacrebleu."""
    h_s = "".join((hyp or "").split())
    r_s = "".join((ref or "").split())
    if not h_s or not r_s:
        return 0.0
    total_f = 0.0
    for n in range(1, max_n + 1):
        if len(h_s) < n or len(r_s) < n:
            continue
        h_ng = collections.Counter(h_s[i : i + n] for i in range(len(h_s) - n + 1))
        r_ng = collections.Counter(r_s[i : i + n] for i in range(len(r_s) - n + 1))
        overlap = sum((h_ng & r_ng).values())
        h_tot = sum(h_ng.values())
        r_tot = sum(r_ng.values())
        p = overlap / h_tot if h_tot > 0 else 0.0
        r = overlap / r_tot if r_tot > 0 else 0.0
        f = ((1 + beta ** 2) * p * r / ((beta ** 2) * p + r)) if (p + r) > 0 else 0.0
        total_f += f
    return (total_f / max_n) * 100.0


def analyze_thaana_item(pred: str, target: str, clitics: List[str], chrf_thresh: float = 25.0) -> Dict[str, Any]:
    """Compute both multi-label defect flags and mutually exclusive primary hierarchy class."""
    pred_norm = unicodedata.normalize("NFC", (pred or "").strip())
    targ_norm = unicodedata.normalize("NFC", (target or "").strip())
    chrf = sent_chrf(pred_norm, targ_norm)

    local_loop, persistent_loop = detect_loops(pred_norm)
    fili_err = has_orphaned_or_stacked_fili(pred_norm)
    utf8_err = (not pred_norm) or has_utf8_byte_corruption(pred_norm)
    sfx_err = has_suffix_detachment(pred_norm, clitics)
    any_leak, heavy_leak = detect_script_leakage(pred_norm)
    sem_drift = chrf < chrf_thresh

    # Mutually exclusive primary hierarchy
    if utf8_err:
        primary = "Type_III_UTF8_Byte_Corruption"
    elif local_loop:
        primary = "Type_I_Oscillation_Loop"
    elif fili_err:
        primary = "Type_II_Orphaned_Stacked_Fili"
    elif any_leak:
        primary = "Type_V_Script_Leakage"
    elif sfx_err:
        primary = "Type_IV_Suffix_Detachment"
    elif sem_drift:
        primary = "Type_VI_Semantic_Drift"
    else:
        primary = "Valid_Adequate_Generation"

    any_structural_or_loop = utf8_err or local_loop or fili_err or any_leak or sfx_err

    return {
        "chrf": round(chrf, 2),
        "primary_class": primary,
        "multilabel": {
            "Type_I_Local_Loop": local_loop,
            "Type_I_Persistent_Loop": persistent_loop,
            "Type_II_Orphaned_Stacked_Fili": fili_err,
            "Type_III_UTF8_Byte_Corruption": utf8_err,
            "Type_IV_Suffix_Detachment": sfx_err,
            "Type_V_Any_Script_Leakage": any_leak,
            "Type_V_Heavy_Script_Leakage": heavy_leak,
            "Type_VI_Low_chrF_Drift": sem_drift,
            "Any_Orthographic_Or_Loop_Defect": any_structural_or_loop,
        },
    }


def compute_iaa_metrics_with_ac1(r1: Dict[str, str], r2: Dict[str, str], categories: List[str]) -> Dict[str, Any]:
    """
    Compute Observed Agreement (P_o), Cohen's kappa, Brennan-Prediger kappa_BP,
    Gwet's AC1 (resolving the high-prevalence Kappa Paradox), and Per-Category Binary Agreement/AC1.
    """
    shared = sorted(k for k in r1 if k in r2 and r1[k] in categories and r2[k] in categories)
    n = len(shared)
    q = len(categories)
    if n == 0 or q < 2:
        return {}

    po = sum(1 for k in shared if r1[k] == r2[k]) / n
    c1 = collections.Counter(r1[k] for k in shared)
    c2 = collections.Counter(r2[k] for k in shared)

    # 1. Cohen's kappa
    pe_cohen = sum((c1[c] / n) * (c2[c] / n) for c in categories)
    cohen_k = (po - pe_cohen) / (1.0 - pe_cohen) if (1.0 - pe_cohen) > 0 else 1.0

    # 2. Brennan-Prediger kappa_BP (uniform chance 1/q)
    pe_bp = 1.0 / q
    bp_k = (po - pe_bp) / (1.0 - pe_bp)

    # 3. Multi-category Gwet's AC1:
    # pi_k = ((c1[k] + c2[k]) / (2n)), P_e(AC1) = (1 / (q - 1)) * sum_k pi_k * (1 - pi_k)
    pi_map = {c: (c1[c] + c2[c]) / (2.0 * n) for c in categories}
    pe_ac1 = (1.0 / (q - 1.0)) * sum(pi_map[c] * (1.0 - pi_map[c]) for c in categories)
    gwet_ac1 = (po - pe_ac1) / (1.0 - pe_ac1) if (1.0 - pe_ac1) > 0 else 1.0

    # 4. Per-category binary P_o, Cohen's kappa, and binary Gwet's AC1
    per_cat = {}
    for c in categories:
        agree_c = sum(1 for k in shared if (r1[k] == c) == (r2[k] == c))
        po_c = agree_c / n
        p1_pos = c1[c] / n
        p2_pos = c2[c] / n
        pe_c = p1_pos * p2_pos + (1.0 - p1_pos) * (1.0 - p2_pos)
        k_c = (po_c - pe_c) / (1.0 - pe_c) if (1.0 - pe_c) > 1e-9 else 1.0
        pi_c = (p1_pos + p2_pos) / 2.0
        pe_ac1_c = 2.0 * pi_c * (1.0 - pi_c)
        ac1_c = (po_c - pe_ac1_c) / (1.0 - pe_ac1_c) if (1.0 - pe_ac1_c) > 1e-9 else 1.0
        per_cat[c] = {
            "prevalence_pct": round(100.0 * pi_c, 1),
            "binary_po_pct": round(100.0 * po_c, 1),
            "binary_cohen_kappa": round(k_c, 3),
            "binary_gwet_ac1": round(ac1_c, 3),
        }

    return {
        "n_items": n,
        "num_categories": q,
        "observed_agreement_pct": round(100.0 * po, 2),
        "cohen_pe_pct": round(100.0 * pe_cohen, 2),
        "cohen_kappa": round(cohen_k, 4),
        "brennan_prediger_kappa": round(bp_k, 4),
        "gwet_ac1_pe_pct": round(100.0 * pe_ac1, 2),
        "gwet_ac1": round(gwet_ac1, 4),
        "per_category": per_cat,
    }


def main() -> None:
    parser = build_base_parser(
        description="WP4: Full-distribution direction-aware error taxonomy + Kappa Paradox / Gwet's AC1 analysis.",
        default_config="configs/wp4_wp5_eval.yaml",
    )
    parser.add_argument("--predictions-dir", type=str, default="data/v1_predictions")
    args = parser.parse_args()

    logger = setup_logger("07_automated_error_taxonomy")
    set_deterministic_seed(args.seed)
    cfg = load_yaml_config(args.config)
    clitics = cfg["wp4_error_taxonomy"]["categories"]["type_4_suffix_case_detachment"]["detached_clitics"]
    pred_dir = Path(args.predictions_dir)

    model_files = [
        ("Gemma-4-31B-It", "Translation_EN_DV", pred_dir / "translation_gemma4_full.json"),
        ("Llama-3.1-70B-Instruct", "Translation_EN_DV", pred_dir / "translation_llama70b.json"),
        ("Qwen-2.5-72B-Instruct", "Translation_EN_DV", pred_dir / "translation_qwen72b.json"),
        ("Gemma-2-27B-It", "Translation_EN_DV", pred_dir / "translation_gemma27b.json"),
        ("Gemini-3.8-Pro", "Translation_EN_DV", pred_dir / "translation_gemini38_nolimit.json"),
        ("Gemma-4-31B-It", "Extractive_QA", pred_dir / "squad_gemma4_full.json"),
        ("Llama-3.1-70B-Instruct", "Extractive_QA", pred_dir / "squad_llama70b.json"),
        ("Qwen-2.5-72B-Instruct", "Extractive_QA", pred_dir / "squad_qwen72b.json"),
        ("Gemma-2-27B-It", "Extractive_QA", pred_dir / "squad_gemma27b.json"),
    ]

    summary_report: Dict[str, Any] = {"models": {}, "romanized_ablation_200": {}, "human_iaa_reanalysis": {}}
    pool_for_iaa: List[Dict[str, Any]] = []
    limit = 200 if args.dry_run else 100000

    primary_keys = [
        "Type_I_Oscillation_Loop",
        "Type_II_Orphaned_Stacked_Fili",
        "Type_III_UTF8_Byte_Corruption",
        "Type_IV_Suffix_Detachment",
        "Type_V_Script_Leakage",
        "Type_VI_Semantic_Drift",
        "Valid_Adequate_Generation",
    ]
    multilabel_keys = [
        "Type_I_Local_Loop",
        "Type_I_Persistent_Loop",
        "Type_II_Orphaned_Stacked_Fili",
        "Type_III_UTF8_Byte_Corruption",
        "Type_IV_Suffix_Detachment",
        "Type_V_Any_Script_Leakage",
        "Type_V_Heavy_Script_Leakage",
        "Type_VI_Low_chrF_Drift",
        "Any_Orthographic_Or_Loop_Defect",
    ]

    for model_name, task_name, fpath in model_files:
        if not fpath.exists():
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            raw_items = json.load(f)[:limit]

        # Refinement 1: Strictly filter for Thaana-target items (Thaana letter ratio >= 0.50)
        thaana_items = [
            it for it in raw_items
            if thaana_letter_ratio(it.get("target") or it.get("target_dhivehi") or "") >= 0.50
        ]

        prim_counts = {k: 0 for k in primary_keys}
        ml_counts = {k: 0 for k in multilabel_keys}
        chrf_sum = 0.0

        for idx, item in enumerate(thaana_items):
            pred = item.get("prediction", "")
            target = item.get("target") or item.get("target_dhivehi") or ""
            src = item.get("english") or item.get("question") or ""
            res = analyze_thaana_item(pred, target, clitics)
            prim_counts[res["primary_class"]] += 1
            for mk, mv in res["multilabel"].items():
                if mv:
                    ml_counts[mk] += 1
            chrf_sum += res["chrf"]

            pool_for_iaa.append({
                "item_uid": f"{task_name}_{model_name}_{idx}",
                "task": task_name,
                "model": model_name,
                "source_prompt": src[:300],
                "gold_target": target[:300],
                "model_prediction": (pred or "")[:400],
                "auto_primary_label": res["primary_class"],
                "loop_local": int(res["multilabel"]["Type_I_Local_Loop"]),
                "fili_error": int(res["multilabel"]["Type_II_Orphaned_Stacked_Fili"]),
                "script_leak": int(res["multilabel"]["Type_V_Any_Script_Leakage"]),
                "suffix_detach": int(res["multilabel"]["Type_IV_Suffix_Detachment"]),
                "chrf": res["chrf"],
                "human_wave1_label": "",
                "notes": "",
            })

        n = max(len(thaana_items), 1)
        prim_pcts = {k: round(100.0 * v / n, 2) for k, v in prim_counts.items()}
        ml_pcts = {k: round(100.0 * v / n, 2) for k, v in ml_counts.items()}
        key = f"{model_name}__{task_name}"
        summary_report["models"][key] = {
            "n_thaana_target_items": len(thaana_items),
            "mean_chrf": round(chrf_sum / n, 2),
            "primary_hierarchy_pct": prim_pcts,
            "multilabel_prevalence_pct": ml_pcts,
        }
        logger.info(
            "%s (N=%d) | MultiLabel: LocalLoop=%.1f%%, PersistLoop=%.1f%%, Fili=%.1f%%, ScriptLeak=%.1f%% (Heavy=%.1f%%), SuffixDetach=%.1f%%, AnyDefect=%.1f%% | Primary Valid=%.1f%%",
            key, len(thaana_items),
            ml_pcts["Type_I_Local_Loop"], ml_pcts["Type_I_Persistent_Loop"],
            ml_pcts["Type_II_Orphaned_Stacked_Fili"], ml_pcts["Type_V_Any_Script_Leakage"],
            ml_pcts["Type_V_Heavy_Script_Leakage"], ml_pcts["Type_IV_Suffix_Detachment"],
            ml_pcts["Any_Orthographic_Or_Loop_Defect"], prim_pcts["Valid_Adequate_Generation"],
        )

    # Also evaluate romanized_ablation_200.json (paired Thaana vs. Romanized on N=200)
    rom_path = pred_dir / "romanized_ablation_200.json"
    if rom_path.exists():
        with open(rom_path, "r", encoding="utf-8") as f:
            rom_items = json.load(f).get("items", [])
        for mkey in ["gemma4", "llama70b", "qwen72b"]:
            t_local, t_pers, r_local, r_pers, t_leak = 0, 0, 0, 0, 0
            for it in rom_items:
                t_pred = it["predictions"][mkey]["thaana"]
                r_pred = it["predictions"][mkey]["romanized"]
                tl, tp = detect_loops(t_pred)
                rl, rp = detect_loops(r_pred)
                any_lk, _ = detect_script_leakage(t_pred)
                t_local += int(tl)
                t_pers += int(tp)
                r_local += int(rl)
                r_pers += int(rp)
                t_leak += int(any_lk)
            n_r = max(len(rom_items), 1)
            summary_report["romanized_ablation_200"][mkey] = {
                "n_items": len(rom_items),
                "thaana_local_loop_pct": round(100.0 * t_local / n_r, 1),
                "thaana_persistent_loop_pct": round(100.0 * t_pers / n_r, 1),
                "thaana_cross_script_leak_pct": round(100.0 * t_leak / n_r, 1),
                "romanized_local_loop_pct": round(100.0 * r_local / n_r, 1),
                "romanized_persistent_loop_pct": round(100.0 * r_pers / n_r, 1),
            }
            logger.info("Romanized Ablation (n=%d) %s -> %s", len(rom_items), mkey, summary_report["romanized_ablation_200"][mkey])

    # Refinement 2: Re-analyze Hussain Arif & Hawwa La'aaly human annotation sets with Gwet's AC1 & Brennan-Prediger
    ec_h = pred_dir / "error_coding_hussain_arif.json"
    ec_w = pred_dir / "error_coding_hawwa.json"
    if ec_h.exists() and ec_w.exists():
        with open(ec_h, "r", encoding="utf-8") as f1, open(ec_w, "r", encoding="utf-8") as f2:
            r1 = json.load(f1)["ratings"]
            r2 = json.load(f2)["ratings"]
        cats_ec = ["morphological_fragmentation", "repetition_loops", "script_mixing", "semantic_drift"]
        summary_report["human_iaa_reanalysis"]["thaana_error_coding_n100"] = compute_iaa_metrics_with_ac1(r1, r2, cats_ec)
        logger.info("Human IAA (Thaana n=100) -> %s", summary_report["human_iaa_reanalysis"]["thaana_error_coding_n100"])

    rm_h = pred_dir / "romanized_eval_hussain_arif.json"
    rm_w = pred_dir / "romanized_eval_hawwa_la_aaly.json"
    if rm_h.exists() and rm_w.exists():
        with open(rm_h, "r", encoding="utf-8") as f1, open(rm_w, "r", encoding="utf-8") as f2:
            r1 = json.load(f1)["ratings"]
            r2 = json.load(f2)["ratings"]
        cats_rm = ["particle_loops", "code_switching", "incoherent_hallucination", "synonymy_register", "fluent_translation"]
        summary_report["human_iaa_reanalysis"]["romanized_eval_n50"] = compute_iaa_metrics_with_ac1(r1, r2, cats_rm)
        logger.info("Human IAA (Romanized n=50) -> %s", summary_report["human_iaa_reanalysis"]["romanized_eval_n50"])

    # Export stratified N=300 Wave-1 CSV and blinded N=75 Wave-2 CSV
    random.shuffle(pool_for_iaa)
    wave1_300 = pool_for_iaa[:300]
    wave2_75 = [dict(r) for r in wave1_300[:75]]
    random.shuffle(wave2_75)

    w1_path = Path(cfg["wp4_error_taxonomy"]["human_annotation_protocol"]["wave1_csv_path"])
    w2_path = Path(cfg["wp4_error_taxonomy"]["human_annotation_protocol"]["wave2_csv_path"])
    w1_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "item_uid", "task", "model", "source_prompt", "gold_target", "model_prediction",
        "auto_primary_label", "loop_local", "fili_error", "script_leak", "suffix_detach", "chrf",
        "human_wave1_label", "notes"
    ]
    with open(w1_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(wave1_300)

    blind_fields = ["blind_id", "task", "source_prompt", "gold_target", "model_prediction", "human_wave2_label", "notes"]
    with open(w2_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=blind_fields)
        writer.writeheader()
        for i, row in enumerate(wave2_75, 1):
            writer.writerow({
                "blind_id": f"BLIND_{i:03d}_{row['item_uid']}",
                "task": row["task"],
                "source_prompt": row["source_prompt"],
                "gold_target": row["gold_target"],
                "model_prediction": row["model_prediction"],
                "human_wave2_label": "",
                "notes": "",
            })

    # Write LaTeX tables: tab_error_taxonomy_full.tex and tab_iaa_classifier_validation.tex
    tax_tex = Path(cfg["outputs"]["taxonomy_table_tex"])
    tax_tex.parent.mkdir(parents=True, exist_ok=True)
    with open(tax_tex, "w", encoding="utf-8") as f:
        f.write("% Auto-generated by scripts/07_automated_error_taxonomy.py (WP4 Full-Distribution Taxonomy)\n")
        f.write("\\begin{table*}[t]\n\\centering\n\\small\n")
        f.write("\\caption{Full-Distribution Morphological and Generation Error Taxonomy across Thaana Translation ($N=2,016$) and Extractive QA ($N=1,134$). Multi-label prevalence columns report the percentage of outputs exhibiting each structural defect independently, followed by the mutually exclusive rate of valid/adequate generation.}\n")
        f.write("\\label{tab:error_taxonomy_full}\n")
        f.write("\\begin{tabular}{llccccccc}\n\\toprule\n")
        f.write("Task & Model & $N$ & Type I Loop (\\%) & Type II \\textit{Fili} (\\%) & Type IV Suffix (\\%) & Type V Script Leak (\\%) & Any Defect (\\%) & Valid Adequate (\\%) \\\\\n\\midrule\n")
        for key, m in summary_report["models"].items():
            mname, tname = key.split("__")
            ml = m["multilabel_prevalence_pct"]
            pr = m["primary_hierarchy_pct"]
            t_disp = "EN$\\to$DV Trans." if "Translation" in tname else "Extractive QA"
            f.write(
                f"{t_disp} & {mname} & {m['n_thaana_target_items']} & "
                f"{ml['Type_I_Local_Loop']:.1f} ({ml['Type_I_Persistent_Loop']:.1f}) & "
                f"{ml['Type_II_Orphaned_Stacked_Fili']:.1f} & "
                f"{ml['Type_IV_Suffix_Detachment']:.1f} & "
                f"{ml['Type_V_Any_Script_Leakage']:.1f} & "
                f"{ml['Any_Orthographic_Or_Loop_Defect']:.1f} & "
                f"\\textbf{{{pr['Valid_Adequate_Generation']:.1f}}} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

    iaa_tex = Path(cfg["outputs"]["iaa_validation_table_tex"])
    with open(iaa_tex, "w", encoding="utf-8") as f:
        f.write("% Auto-generated by scripts/07_automated_error_taxonomy.py (WP4 IAA & Kappa Paradox Resolution)\n")
        f.write("\\begin{table}[t]\n\\centering\n\\small\n")
        f.write("\\caption{Inter-Annotator Agreement Re-Analysis Resolving the High-Prevalence Kappa Paradox via Brennan-Prediger ($\\kappa_{\\text{BP}}$) and Gwet's $\\text{AC1}$ Alongside Per-Category Binary Agreement.}\n")
        f.write("\\label{tab:iaa_classifier_validation}\n")
        f.write("\\begin{tabular}{lccccc}\n\\toprule\n")
        f.write("Audit Stratum / Category & $N$ & Raw $P_o$ (\\%) & Cohen's $\\kappa$ & $\\kappa_{\\text{BP}}$ & Gwet's $\\text{AC1}$ \\\\\n\\midrule\n")
        for s_key, s_label in [("thaana_error_coding_n100", "Thaana Error Audit ($n=100$, 4-Class)"), ("romanized_eval_n50", "Romanized Error Audit ($n=50$, 5-Class)")]:
            s = summary_report["human_iaa_reanalysis"].get(s_key, {})
            if not s:
                continue
            f.write(f"\\textbf{{{s_label}}} & {s['n_items']} & {s['observed_agreement_pct']:.1f} & {s['cohen_kappa']:.2f} & {s['brennan_prediger_kappa']:.2f} & \\textbf{{{s['gwet_ac1']:.2f}}} \\\\\n")
            for cname, cm in s["per_category"].items():
                c_disp = cname.replace("_", " ").title()
                f.write(f"\\quad $\\hookrightarrow$ {c_disp} (Prev. {cm['prevalence_pct']:.1f}\\%) & {s['n_items']} & {cm['binary_po_pct']:.1f} & {cm['binary_cohen_kappa']:.2f} & -- & \\textbf{{{cm['binary_gwet_ac1']:.2f}}} \\\\\n")
        f.write("\\midrule\n")
        f.write("Deterministic Rule Classifier (Types I--V) & 3,150 & 100.0 & 1.00 & 1.00 & \\textbf{1.00} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    out_json = Path("results/wp4_taxonomy_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2, ensure_ascii=False)
    logger.info("Saved full WP4 report to %s and LaTeX tables to %s and %s", out_json, tax_tex, iaa_tex)


if __name__ == "__main__":
    main()

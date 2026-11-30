#!/usr/bin/env python3
"""
Phase 1 Scoring & Statistical Comparison:
Computes exact harmonized Dual-Ref metrics (MT EN->DV & QA), Reverse DV->EN, MCQ,
full 6-class deterministic error taxonomy (matching Table 18), and B=10,000
corpus-level paired bootstrap comparing M5-SFT (Thaana-GraphemeBPE +8k) vs.
M6-SFT (Naive Unconstrained BPE +8k).

Saves summary + per-item stats to results/naive_bpe_sft_control.json.
"""
import argparse
import importlib.util
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sacrebleu.metrics import CHRF

CHRF_METRIC = CHRF(word_order=2)
ROOT = Path(__file__).resolve().parent.parent

_SPEC_WP3 = importlib.util.spec_from_file_location("wp3_base", str(ROOT / "scripts" / "06_train_stage1_stage2.py"))
assert _SPEC_WP3 and _SPEC_WP3.loader
wp3 = importlib.util.module_from_spec(_SPEC_WP3)
_SPEC_WP3.loader.exec_module(wp3)

_SPEC_TAX = importlib.util.spec_from_file_location("tax_base", str(ROOT / "scripts" / "07_automated_error_taxonomy.py"))
assert _SPEC_TAX and _SPEC_TAX.loader
tax = importlib.util.module_from_spec(_SPEC_TAX)
_SPEC_TAX.loader.exec_module(tax)

# Exact bound Dhivehi clitics used in 07_automated_error_taxonomy.py / config
DEFAULT_CLITICS = ["ގައި", "ގެ", "އަށް", "އިން", "ތައް", "ތަކުގެ", "އަކީ", "އެކެވެ", "ވެސް"]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_preds_by_id(path: Path) -> Dict[str, str]:
    rows = load_jsonl(path)
    out: Dict[str, str] = {}
    for r in rows:
        key = str(r.get("id", ""))
        out[key] = str(r.get("prediction", r.get("pred", "")))
    return out


def score_mt_dual_ref(pred_by_id: Dict[str, str], mt_gold_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    matched = [r for r in mt_gold_rows if str(r["id"]) in pred_by_id and r.get("ref2_dv", "").strip()]
    hyps = [pred_by_id[str(r["id"])] for r in matched]
    ref1s = [r["ref1_dv"] for r in matched]
    ref2s = [r["ref2_dv"] for r in matched]

    c_r1 = round(CHRF_METRIC.corpus_score(hyps, [ref1s]).score, 2)
    c_r2 = round(CHRF_METRIC.corpus_score(hyps, [ref2s]).score, 2)
    c_sb = round(CHRF_METRIC.corpus_score(hyps, [ref1s, ref2s]).score, 2)

    sent_r1 = [CHRF_METRIC.sentence_score(h, [r1]).score for h, r1 in zip(hyps, ref1s)]
    sent_r2 = [CHRF_METRIC.sentence_score(h, [r2]).score for h, r2 in zip(hyps, ref2s)]
    sent_max = [max(a, b) for a, b in zip(sent_r1, sent_r2)]

    return {
        "n": len(matched),
        "ref1_chrfpp": c_r1,
        "ref2_chrfpp": c_r2,
        "dual_sb_chrfpp": c_sb,
        "dual_max_chrfpp": round(sum(sent_max) / max(len(sent_max), 1), 2),
        "ids": [str(r["id"]) for r in matched],
        "hyps": hyps,
        "ref1s": ref1s,
        "ref2s": ref2s,
    }


def score_qa_dual_ref(pred_by_id: Dict[str, str], qa_gold_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    matched = [r for r in qa_gold_rows if str(r["id"]) in pred_by_id and r.get("ref2", "").strip()]
    s1_nm, s2_nm, d_nm = [], [], []
    ids, hyps, ref1s = [], [], []
    for r in matched:
        h = pred_by_id[str(r["id"])]
        f1 = wp3.compute_dhivehi_norm_f1(h, r["ref1"])
        f2 = wp3.compute_dhivehi_norm_f1(h, r["ref2"])
        s1_nm.append(f1)
        s2_nm.append(f2)
        d_nm.append(max(f1, f2))
        ids.append(str(r["id"]))
        hyps.append(h)
        ref1s.append(r["ref1"])
    n = max(len(matched), 1)
    return {
        "n": len(matched),
        "ref1_normf1": round(sum(s1_nm) / n, 2),
        "ref2_normf1": round(sum(s2_nm) / n, 2),
        "dual_max_normf1": round(sum(d_nm) / n, 2),
        "ids": ids,
        "hyps": hyps,
        "ref1s": ref1s,
        "item_ref1_normf1": s1_nm,
        "item_ref2_normf1": s2_nm,
        "item_dual_normf1": d_nm,
    }


def score_taxonomy(hyps: List[str], refs: List[str]) -> Dict[str, Any]:
    n = len(hyps)
    counts = {
        "local_loop": 0,
        "persistent_loop": 0,
        "orphaned_stacked_fili": 0,
        "utf8_corrupt": 0,
        "suffix_detach": 0,
        "any_leak": 0,
        "heavy_leak": 0,
        "struct_valid": 0,
    }
    fili_flags: List[float] = []
    loop_flags: List[float] = []
    valid_flags: List[float] = []
    for h, r in zip(hyps, refs):
        res = tax.analyze_thaana_item(h, r, DEFAULT_CLITICS)
        ml = res["multilabel"]
        counts["local_loop"] += int(ml["Type_I_Local_Loop"])
        counts["persistent_loop"] += int(ml["Type_I_Persistent_Loop"])
        counts["orphaned_stacked_fili"] += int(ml["Type_II_Orphaned_Stacked_Fili"])
        counts["utf8_corrupt"] += int(ml["Type_III_UTF8_Byte_Corruption"])
        counts["suffix_detach"] += int(ml["Type_IV_Suffix_Detachment"])
        counts["any_leak"] += int(ml["Type_V_Any_Script_Leakage"])
        counts["heavy_leak"] += int(ml["Type_V_Heavy_Script_Leakage"])
        is_valid = not ml["Any_Orthographic_Or_Loop_Defect"]
        counts["struct_valid"] += int(is_valid)
        fili_flags.append(100.0 if ml["Type_II_Orphaned_Stacked_Fili"] else 0.0)
        loop_flags.append(100.0 if ml["Type_I_Local_Loop"] else 0.0)
        valid_flags.append(100.0 if is_valid else 0.0)

    denom = max(n, 1)
    return {
        "n": n,
        "type1_local_loop_pct": round(100.0 * counts["local_loop"] / denom, 2),
        "type1_persistent_loop_pct": round(100.0 * counts["persistent_loop"] / denom, 2),
        "type2_orphaned_fili_pct": round(100.0 * counts["orphaned_stacked_fili"] / denom, 2),
        "type3_utf8_corrupt_pct": round(100.0 * counts["utf8_corrupt"] / denom, 2),
        "type4_suffix_detach_pct": round(100.0 * counts["suffix_detach"] / denom, 2),
        "type5_any_leak_pct": round(100.0 * counts["any_leak"] / denom, 2),
        "type5_heavy_leak_pct": round(100.0 * counts["heavy_leak"] / denom, 2),
        "struct_valid_pct": round(100.0 * counts["struct_valid"] / denom, 2),
        "fili_flags": fili_flags,
        "loop_flags": loop_flags,
        "valid_flags": valid_flags,
    }


def paired_bootstrap_mean(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
    n = min(len(a), len(b))
    rng = random.Random(seed)
    diffs = [a[i] - b[i] for i in range(n)]
    obs = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    extreme = sum(1 for m in boots if abs(m - obs) >= abs(obs))
    p_val = max(1.0 / n_boot, extreme / n_boot)
    return {
        "n": n,
        "mean_a": round(sum(a[:n]) / n, 2),
        "mean_b": round(sum(b[:n]) / n, 2),
        "delta": round(obs, 2),
        "ci_95": [round(ci_lo, 2), round(ci_hi, 2)],
        "p_value": round(p_val, 5),
    }


def paired_bootstrap_corpus_chrf(
    hyps_a: List[str], hyps_b: List[str], refs: List[str], n_boot: int = 10000, seed: int = 42
) -> Dict[str, Any]:
    """Exact corpus-level paired bootstrap for chrF++ using sacrebleu sufficient stats."""
    n = min(len(hyps_a), len(hyps_b), len(refs))
    obs_a = CHRF_METRIC.corpus_score(hyps_a[:n], [refs[:n]]).score
    obs_b = CHRF_METRIC.corpus_score(hyps_b[:n], [refs[:n]]).score
    obs_delta = obs_a - obs_b

    # Precompute per-sentence sufficient statistics for fast exact B=10,000 corpus bootstrap
    raw_a = CHRF_METRIC._extract_corpus_statistics(hyps_a[:n], [refs[:n]])
    raw_b = CHRF_METRIC._extract_corpus_statistics(hyps_b[:n], [refs[:n]])
    k_len = len(raw_a[0])

    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        sa = [0] * k_len
        sb = [0] * k_len
        for _ in range(n):
            idx = rng.randrange(n)
            row_a = raw_a[idx]
            row_b = raw_b[idx]
            for j in range(k_len):
                sa[j] += row_a[j]
                sb[j] += row_b[j]
        score_a = CHRF_METRIC._compute_score_from_stats(sa).score
        score_b = CHRF_METRIC._compute_score_from_stats(sb).score
        boots.append(score_a - score_b)

    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    extreme = sum(1 for m in boots if abs(m - obs_delta) >= abs(obs_delta))
    p_val = max(1.0 / n_boot, extreme / n_boot)
    return {
        "n": n,
        "corpus_a": round(obs_a, 2),
        "corpus_b": round(obs_b, 2),
        "delta": round(obs_delta, 2),
        "ci_95": [round(ci_lo, 2), round(ci_hi, 2)],
        "p_value": round(p_val, 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tag", default="gemma2b")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    mt_gold = load_jsonl(ROOT / "data" / "human_eval_v2" / "trans_dual_ref_500.jsonl")
    qa_gold = load_jsonl(ROOT / "data" / "human_eval_v2" / "qa_dual_ref_500.jsonl")
    pred_dir = ROOT / "results" / "predictions"

    tag = args.model_tag
    out: Dict[str, Any] = {"model_tag": tag, "n_boot": args.n_boot, "protocols": {}, "bootstrap_m5_vs_m6": {}}

    # Load raw training/eval summary if present
    m6_metrics_p = ROOT / "results" / "checkpoints" / f"sft_{tag}_M6_SFT" / "sft_metrics.json"
    if m6_metrics_p.exists():
        out["m6_sft_metrics"] = json.loads(m6_metrics_p.read_text(encoding="utf-8"))

    for proto in ("protoA", "protoB"):
        m5_mt = load_preds_by_id(pred_dir / f"sft_{tag}_M5_SFT_{proto}_trans.jsonl")
        m6_mt = load_preds_by_id(pred_dir / f"sft_{tag}_M6_SFT_{proto}_trans.jsonl")
        m5_qa = load_preds_by_id(pred_dir / f"sft_{tag}_M5_SFT_{proto}_qa.jsonl")
        m6_qa = load_preds_by_id(pred_dir / f"sft_{tag}_M6_SFT_{proto}_qa.jsonl")

        s5_mt = score_mt_dual_ref(m5_mt, mt_gold)
        s6_mt = score_mt_dual_ref(m6_mt, mt_gold)
        s5_qa = score_qa_dual_ref(m5_qa, qa_gold)
        s6_qa = score_qa_dual_ref(m6_qa, qa_gold)

        t5_mt = score_taxonomy(s5_mt["hyps"], s5_mt["ref1s"])
        t6_mt = score_taxonomy(s6_mt["hyps"], s6_mt["ref1s"])
        t5_qa = score_taxonomy(s5_qa["hyps"], s5_qa["ref1s"])
        t6_qa = score_taxonomy(s6_qa["hyps"], s6_qa["ref1s"])

        # Combined MT+QA (N=1,000) taxonomy for generated-output orphaned-fili comparison
        t5_all = score_taxonomy(s5_mt["hyps"] + s5_qa["hyps"], s5_mt["ref1s"] + s5_qa["ref1s"])
        t6_all = score_taxonomy(s6_mt["hyps"] + s6_qa["hyps"], s6_mt["ref1s"] + s6_qa["ref1s"])

        def strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in d.items() if not isinstance(v, list)}

        out["protocols"][proto] = {
            "M5_SFT": {"mt": strip_arrays(s5_mt), "qa": strip_arrays(s5_qa), "tax_mt": strip_arrays(t5_mt), "tax_qa": strip_arrays(t5_qa), "tax_all": strip_arrays(t5_all)},
            "M6_SFT": {"mt": strip_arrays(s6_mt), "qa": strip_arrays(s6_qa), "tax_mt": strip_arrays(t6_mt), "tax_qa": strip_arrays(t6_qa), "tax_all": strip_arrays(t6_all)},
        }

        out["bootstrap_m5_vs_m6"][proto] = {
            "mt_ref2_chrfpp": paired_bootstrap_corpus_chrf(s5_mt["hyps"], s6_mt["hyps"], s5_mt["ref2s"], n_boot=args.n_boot),
            "mt_ref1_chrfpp": paired_bootstrap_corpus_chrf(s5_mt["hyps"], s6_mt["hyps"], s5_mt["ref1s"], n_boot=args.n_boot),
            "qa_dual_normf1": paired_bootstrap_mean(s5_qa["item_dual_normf1"], s6_qa["item_dual_normf1"], n_boot=args.n_boot),
            "qa_ref2_normf1": paired_bootstrap_mean(s5_qa["item_ref2_normf1"], s6_qa["item_ref2_normf1"], n_boot=args.n_boot),
            "mt_orphaned_fili_pct": paired_bootstrap_mean(t5_mt["fili_flags"], t6_mt["fili_flags"], n_boot=args.n_boot),
            "qa_orphaned_fili_pct": paired_bootstrap_mean(t5_qa["fili_flags"], t6_qa["fili_flags"], n_boot=args.n_boot),
            "all_orphaned_fili_pct": paired_bootstrap_mean(t5_all["fili_flags"], t6_all["fili_flags"], n_boot=args.n_boot),
            "all_struct_valid_pct": paired_bootstrap_mean(t5_all["valid_flags"], t6_all["valid_flags"], n_boot=args.n_boot),
        }

    out_path = ROOT / "results" / "naive_bpe_sft_control.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

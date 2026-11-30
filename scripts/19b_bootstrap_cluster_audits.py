#!/usr/bin/env python3
"""
Zero-GPU CPU verification audits addressing all Major Revision statistical,
control, and diagnostic questions from the 5-seat ACM TALLIP peer review.
Saves results to results/tallip_major_revision_audits.json.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path("/Users/ubaidhullahhameed/projects/dhivehi-bench-v2")


def paired_bootstrap(a: List[float], b: List[float], n_boot: int = 1000, seed: int = 42) -> Dict:
    import random
    n = min(len(a), len(b))
    rng = random.Random(seed)
    diffs = [a[i] - b[i] for i in range(n)]
    obs = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    centered = [m - obs for m in boots]
    extreme = sum(1 for c in centered if abs(c) >= abs(obs))
    p = max(1.0 / n_boot, extreme / n_boot)
    return {
        "n": n,
        "mean_a": round(sum(a[:n]) / n, 2),
        "mean_b": round(sum(b[:n]) / n, 2),
        "delta": round(obs, 2),
        "ci_95": [round(lo, 2), round(hi, 2)],
        "p_raw": round(p, 4),
    }


def holm_bonferroni(p_dict: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 4)
    return adj


def main():
    out = {}

    # -------------------------------------------------------------------------
    # 1. Protocol-A-matched bootstrap (Gemma-2-2B M5-SFT Proto A vs Gemini-3.8-Pro & Gemma-4-31B-It)
    #    + Holm-Bonferroni across all paired tests
    # -------------------------------------------------------------------------
    from sacrebleu.metrics import CHRF
    chrf_pp = CHRF(word_order=2)
    tr_rows = [json.loads(l) for l in open(ROOT / "data/human_eval_v2/trans_dual_ref_500.jsonl") if l.strip()]

    def load_trans_preds(path: Path, is_frontier: bool = False) -> Dict[str, str]:
        if is_frontier:
            rows = json.loads(path.read_text())
            by_en = {str(r.get("english", "")).strip(): str(r.get("prediction", "")) for r in rows if r.get("english")}
            return {str(r["id"]): by_en[r["source_en"].strip()] for r in tr_rows if r["source_en"].strip() in by_en}
        return {str(r["id"]): r["prediction"] for r in (json.loads(l) for l in open(path) if l.strip())}

    p_m5_a = load_trans_preds(ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoA_trans.jsonl")
    p_m5_b = load_trans_preds(ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoB_trans.jsonl")
    p_gem38 = load_trans_preds(ROOT / "data/v1_repo/results/translation_gemini38.json", is_frontier=True)
    p_gem4 = load_trans_preds(ROOT / "data/v1_repo/results/translation_gemma4_full.json", is_frontier=True)

    def sent_scores(preds: Dict[str, str]) -> Dict[str, float]:
        return {
            str(r["id"]): chrf_pp.sentence_score(preds[str(r["id"])], [r["ref2_dv"]]).score
            for r in tr_rows if str(r["id"]) in preds
        }

    s_m5_a = sent_scores(p_m5_a)
    s_m5_b = sent_scores(p_m5_b)
    s_gem38 = sent_scores(p_gem38)
    s_gem4 = sent_scores(p_gem4)

    common_a38 = sorted(set(s_m5_a) & set(s_gem38))
    common_a4 = sorted(set(s_m5_a) & set(s_gem4))
    boot_a_vs_38 = paired_bootstrap([s_m5_a[i] for i in common_a38], [s_gem38[i] for i in common_a38])
    boot_a_vs_4 = paired_bootstrap([s_m5_a[i] for i in common_a4], [s_gem4[i] for i in common_a4])

    # Load existing 18 bootstrap tests and apply Holm-Bonferroni across all 20 tests
    wp5 = json.loads((ROOT / "results/wp5_expanded_human_eval.json").read_text())
    all_p = {}
    for grp, d in wp5["paired_bootstrap_1000"].items():
        for k, v in d.items():
            all_p[f"{grp}:{k}"] = v["p_value"]
    all_p["trans_chrf_pp:gemma2b_M5_protoA_vs_Gemini38Pro_ref2"] = boot_a_vs_38["p_raw"]
    all_p["trans_chrf_pp:gemma2b_M5_protoA_vs_Gemma4_31B_ref2"] = boot_a_vs_4["p_raw"]
    holm_20 = holm_bonferroni(all_p)
    holm_18 = holm_bonferroni({k: v for k, v in all_p.items() if "protoA_vs_Gem" not in k})

    out["protocol_a_bootstrap"] = {
        "gemma2b_M5_protoA_vs_Gemini38Pro_ref2": boot_a_vs_38,
        "gemma2b_M5_protoA_vs_Gemma4_31B_ref2": boot_a_vs_4,
        "holm_18_key_p": {
            "gemma2b_M5_protoB_vs_Gemini38Pro_ref2": holm_18["trans_chrf_pp:gemma2b_M5_protoB_vs_Gemini38Pro_ref2"],
            "gemma2b_M5_protoB_vs_Gemma4_31B_ref2": holm_18["trans_chrf_pp:gemma2b_M5_protoB_vs_Gemma4_31B_ref2"],
        },
        "holm_20_key_p": {
            "gemma2b_M5_protoA_vs_Gemini38Pro_ref2": holm_20["trans_chrf_pp:gemma2b_M5_protoA_vs_Gemini38Pro_ref2"],
            "gemma2b_M5_protoA_vs_Gemma4_31B_ref2": holm_20["trans_chrf_pp:gemma2b_M5_protoA_vs_Gemma4_31B_ref2"],
            "gemma2b_M5_protoB_vs_Gemini38Pro_ref2": holm_20["trans_chrf_pp:gemma2b_M5_protoB_vs_Gemini38Pro_ref2"],
        },
    }

    # -------------------------------------------------------------------------
    # 2. Exact N=446-aligned frontier QA Dual-Ref scores
    # -------------------------------------------------------------------------
    import importlib.util
    spec = importlib.util.spec_from_file_location("wp3_base", str(ROOT / "scripts/06_train_stage1_stage2.py"))
    wp3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp3)

    qa_rows = [json.loads(l) for l in open(ROOT / "data/human_eval_v2/qa_dual_ref_500.jsonl") if l.strip()]
    adapted_ids = {str(json.loads(l)["id"]) for l in open(ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoB_qa.jsonl") if l.strip()}
    qa_446 = [r for r in qa_rows if str(r["id"]) in adapted_ids and r.get("ref2", "").strip()]

    frontier_qa_files = {
        "Gemma-4-31B-It": ROOT / "data/v1_repo/results/squad_gemma4_full.json",
        "Gemini-3.8-Pro": ROOT / "data/v1_repo/results/squad_gemini38.json",
        "Llama-3.1-70B-Instruct": ROOT / "data/v1_repo/results/squad_llama70b.json",
        "Qwen-2.5-72B-Instruct": ROOT / "data/v1_repo/results/squad_qwen72b.json",
        "Gemma-2-27B-It": ROOT / "data/v1_repo/results/squad_gemma27b.json",
    }
    qa_446_scores = {}
    for fname, fp in frontier_qa_files.items():
        f_rows = json.loads(fp.read_text())
        by_q = {str(r.get("question", "")).strip(): str(r.get("prediction", "")) for r in f_rows if r.get("question")}
        r1s, r2s, duals = [], [], []
        for r in qa_446:
            q = (r.get("question_original") or r["question"]).strip()
            pr = by_q[q]
            v1 = wp3.compute_dhivehi_norm_f1(pr, r["ref1"])
            v2 = wp3.compute_dhivehi_norm_f1(pr, r["ref2"])
            r1s.append(v1)
            r2s.append(v2)
            duals.append(max(v1, v2))
        n = len(duals)
        qa_446_scores[fname] = {
            "n": n,
            "ref1_nf1": round(sum(r1s) / n, 2),
            "ref2_nf1": round(sum(r2s) / n, 2),
            "dual_nf1": round(sum(duals) / n, 2),
        }
    out["frontier_qa_aligned_446"] = qa_446_scores

    # -------------------------------------------------------------------------
    # 3. Bleed% breakdown on Gemma-2-2B M5-SFT (Proto B) & Qwen2.5-3B M5-SFT (Proto B)
    #    Distinguish benign Latin/ASCII letters (proper nouns/acronyms) vs non-Latin foreign scripts (Arabic/Indic/CJK)
    # -------------------------------------------------------------------------
    def classify_bleed(path: Path) -> Dict:
        rows = [json.loads(l) for l in open(path) if l.strip()]
        n = len(rows)
        any_non_th = 0
        latin_only_non_th = 0
        non_latin_foreign = 0
        heavy_non_th = 0
        for r in rows:
            txt = r.get("prediction", "") or ""
            letters = [c for c in txt if unicodedata.category(c).startswith("L")]
            non_th = [c for c in letters if not (0x0780 <= ord(c) <= 0x07B1)]
            if non_th:
                any_non_th += 1
                has_non_latin = any(ord(c) > 0x024F for c in non_th)
                if has_non_latin:
                    non_latin_foreign += 1
                else:
                    latin_only_non_th += 1
                if len(non_th) / max(len(letters), 1) > 0.10:
                    heavy_non_th += 1
        return {
            "n": n,
            "any_non_thaana_pct": round(100.0 * any_non_th / n, 1),
            "latin_only_pct": round(100.0 * latin_only_non_th / n, 1),
            "non_latin_foreign_script_pct": round(100.0 * non_latin_foreign / n, 1),
            "heavy_gt10pct_non_thaana_pct": round(100.0 * heavy_non_th / n, 1),
        }

    out["bleed_breakdown"] = {
        "gemma2b_M5_SFT_protoB_trans": classify_bleed(ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoB_trans.jsonl"),
        "gemma2b_M0_SFT_protoB_trans": classify_bleed(ROOT / "results/predictions/sft_gemma2b_M0_SFT_protoB_trans.jsonl"),
        "qwen3b_M5_SFT_protoB_trans": classify_bleed(ROOT / "results/predictions/sft_qwen3b_M5_SFT_protoB_trans.jsonl"),
    }

    # -------------------------------------------------------------------------
    # 4. Specific Positive Agreement (P_pos) on Romanized Confusion Matrix (Table 23)
    # -------------------------------------------------------------------------
    cm = [
        [17, 1, 4, 0, 0],   # Loops
        [0, 4, 2, 2, 0],    # Code-Switch
        [1, 1, 12, 4, 0],   # Incoherent
        [0, 1, 0, 0, 0],    # Synonymy
        [0, 0, 1, 0, 0],    # Fluent
    ]
    names = ["Particle Loops", "Code Switching", "Incoherent Hallucination", "Synonymy Register", "Fluent Translation"]
    ppos = {}
    for i, nm in enumerate(names):
        tp = cm[i][i]
        row_s = sum(cm[i])
        col_s = sum(cm[r][i] for r in range(5))
        ppos[nm] = {
            "tp": tp,
            "rater1_pos": row_s,
            "rater2_pos": col_s,
            "p_pos_pct": round(100.0 * (2 * tp) / (row_s + col_s), 1) if (row_s + col_s) else 0.0,
        }
    out["romanized_p_pos"] = ppos

    # -------------------------------------------------------------------------
    # 5. Check SFT training target length & max_new_tokens in 09_train_sft_comparison.py
    # -------------------------------------------------------------------------
    sft_script = (ROOT / "scripts/09_train_sft_comparison.py").read_text()
    m_max_new = re.findall(r"max_new_tokens\s*=\s*\d+", sft_script)
    m_max_len = re.findall(r"max_(?:src|tgt|seq|source|target)_len\s*=\s*\d+", sft_script)
    # Estimate % of Dhivehi-Adapt-Mix targets exceeding 256 bytes/tokens under Qwen2.5 M0
    adapt_files = list((ROOT / "data").rglob("*adapt_mix*.jsonl"))
    trunc_info = {"eval_max_new_tokens_matches": list(set(m_max_new)), "max_len_matches": list(set(m_max_len))}
    if adapt_files:
        af = adapt_files[0]
        tgt_bytes = []
        for line in open(af):
            if not line.strip():
                continue
            r = json.loads(line)
            tgt = r.get("target") or r.get("output") or r.get("assistant") or ""
            if not tgt and "messages" in r:
                tgt = r["messages"][-1].get("content", "")
            # Under Qwen2.5 M0, Thaana is ~1.09 bytes/tok -> tok_est ~= utf8_bytes / 1.09
            tgt_bytes.append(len(tgt.encode("utf-8")))
        n_tot = len(tgt_bytes)
        gt256_bytes = sum(1 for b in tgt_bytes if b > 256)
        gt280_bytes = sum(1 for b in tgt_bytes if b / 1.09 > 256)
        trunc_info.update({
            "file": str(af.name),
            "n_examples": n_tot,
            "gt_256_utf8_bytes_pct": round(100.0 * gt256_bytes / max(n_tot, 1), 2),
            "est_gt_256_qwen_m0_toks_pct": round(100.0 * gt280_bytes / max(n_tot, 1), 2),
            "median_tgt_utf8_bytes": sorted(tgt_bytes)[n_tot // 2] if n_tot else 0,
            "p90_tgt_utf8_bytes": sorted(tgt_bytes)[int(0.9 * n_tot)] if n_tot else 0,
        })
    out["sft_truncation_audit"] = trunc_info

    # -------------------------------------------------------------------------
    # 6. Check the 1/50 Saruna infini-gram hit
    # -------------------------------------------------------------------------
    cpu_aud = json.loads((ROOT / "results/stanford_review_cpu_audits.json").read_text())
    ig = cpu_aud.get("Q5_infinigram_exposure", {})
    out["infinigram_saruna_hits"] = [
        x for x in ig.get("strata", {}).get("offline_saruna", {}).get("queries", [])
        if x.get("count", 0) > 0
    ] if isinstance(ig.get("strata", {}).get("offline_saruna"), dict) else ig.get("offline_saruna", {})

    out_path = ROOT / "results/tallip_major_revision_audits.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

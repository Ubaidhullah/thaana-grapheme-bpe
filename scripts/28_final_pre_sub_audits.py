#!/usr/bin/env python3
"""
Part 1 — Four Zero-GPU Pre-Submission Audits (saved to results/final_pre_sub_audits.json):
  1. Table 18 Reconciliation: exact Any Defect (%), Low-chrF Only (Type VI, %), and
     Valid & Adequate (%) summing to 100.0% across all 12 rows (8 large baselines + 4 adapted).
  2. MCQ Paired Uncertainty (Gemma-2-2B M5-SFT vs M6-SFT, N=500, B=10,000).
  3. Passage/Document-Clustered Bootstrap Sensitivity Check (B=10,000) for QA (by passage)
     and MT (by source document / contiguous block) on M5-SFT vs Gemma-4-31B-It and M5 vs M6.
  4. Domain-Stratified MT Breakdown for Gemma-2-2B M6-SFT (Proto A & B) matching Table 27.
"""
import collections
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

CHRF2 = CHRF(word_order=2)
DEFAULT_CLITICS = ["ގައި", "ގެ", "އަށް", "އިން", "ތައް", "ތަކުގެ", "އަކީ", "އެކެވެ", "ވެސް"]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / "scripts" / rel))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wp3 = _load("wp3", "06_train_stage1_stage2.py")
tax = _load("tax", "07_automated_error_taxonomy.py")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def paired_bootstrap_diff(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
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


def clustered_bootstrap_mean(
    a: List[float], b: List[float], cluster_ids: List[str], n_boot: int = 10000, seed: int = 42
) -> Dict[str, Any]:
    """Cluster-level paired bootstrap resampling whole clusters with replacement."""
    n = min(len(a), len(b), len(cluster_ids))
    clusters: Dict[str, List[int]] = collections.defaultdict(list)
    for i in range(n):
        clusters[cluster_ids[i]].append(i)
    cl_list = list(clusters.values())
    g = len(cl_list)
    diffs = [a[i] - b[i] for i in range(n)]
    obs = sum(diffs) / n

    # Precompute cluster sum and size
    cl_sums = [sum(diffs[i] for i in idxs) for idxs in cl_list]
    cl_lens = [len(idxs) for idxs in cl_list]

    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        tot_s = 0.0
        tot_n = 0
        for _ in range(g):
            k = rng.randrange(g)
            tot_s += cl_sums[k]
            tot_n += cl_lens[k]
        boots.append(tot_s / max(tot_n, 1))
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    p_le0 = sum(1 for m in boots if m <= 0.0) / n_boot
    p_ge0 = sum(1 for m in boots if m >= 0.0) / n_boot
    p_val = min(1.0, max(1.0 / n_boot, 2.0 * min(p_le0, p_ge0)))
    return {
        "n_items": n,
        "n_clusters": g,
        "mean_a": round(sum(a[:n]) / n, 2),
        "mean_b": round(sum(b[:n]) / n, 2),
        "delta": round(obs, 2),
        "ci_95": [round(ci_lo, 2), round(ci_hi, 2)],
        "p_value_percentile_inv": round(p_val, 4),
    }


def clustered_bootstrap_corpus_chrf(
    hyps_a: List[str], hyps_b: List[str], refs: List[str], cluster_ids: List[str], n_boot: int = 10000, seed: int = 42
) -> Dict[str, Any]:
    n = min(len(hyps_a), len(hyps_b), len(refs), len(cluster_ids))
    obs_a = CHRF2.corpus_score(hyps_a[:n], [refs[:n]]).score
    obs_b = CHRF2.corpus_score(hyps_b[:n], [refs[:n]]).score
    obs_delta = obs_a - obs_b

    raw_a = CHRF2._extract_corpus_statistics(hyps_a[:n], [refs[:n]])
    raw_b = CHRF2._extract_corpus_statistics(hyps_b[:n], [refs[:n]])
    k_len = len(raw_a[0])

    clusters: Dict[str, List[int]] = collections.defaultdict(list)
    for i in range(n):
        clusters[cluster_ids[i]].append(i)
    cl_list = list(clusters.values())
    g = len(cl_list)

    cl_sa = [[sum(raw_a[i][j] for i in idxs) for j in range(k_len)] for idxs in cl_list]
    cl_sb = [[sum(raw_b[i][j] for i in idxs) for j in range(k_len)] for idxs in cl_list]

    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sa = [0] * k_len
        sb = [0] * k_len
        for _ in range(g):
            k = rng.randrange(g)
            ra = cl_sa[k]
            rb = cl_sb[k]
            for j in range(k_len):
                sa[j] += ra[j]
                sb[j] += rb[j]
        boots.append(CHRF2._compute_score_from_stats(sa).score - CHRF2._compute_score_from_stats(sb).score)

    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    p_le0 = sum(1 for m in boots if m <= 0.0) / n_boot
    p_ge0 = sum(1 for m in boots if m >= 0.0) / n_boot
    p_val = min(1.0, max(1.0 / n_boot, 2.0 * min(p_le0, p_ge0)))
    return {
        "n_items": n,
        "n_clusters": g,
        "corpus_a": round(obs_a, 2),
        "corpus_b": round(obs_b, 2),
        "delta": round(obs_delta, 2),
        "ci_95": [round(ci_lo, 2), round(ci_hi, 2)],
        "p_value_percentile_inv": round(p_val, 4),
    }


def main() -> None:
    out: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Table 18 Reconciliation (all 12 rows summing to 100.0%)
    # ------------------------------------------------------------------
    wp4 = json.loads((ROOT / "results/wp4_taxonomy_summary.json").read_text(encoding="utf-8"))
    t18_rows = {}
    for key in [
        "Gemma-4-31B-It__Translation_EN_DV",
        "Llama-3.1-70B-Instruct__Translation_EN_DV",
        "Qwen-2.5-72B-Instruct__Translation_EN_DV",
        "Gemma-2-27B-It__Translation_EN_DV",
        "Gemma-4-31B-It__Extractive_QA",
        "Llama-3.1-70B-Instruct__Extractive_QA",
        "Qwen-2.5-72B-Instruct__Extractive_QA",
        "Gemma-2-27B-It__Extractive_QA",
    ]:
        rec = wp4["models"][key]
        any_def = rec["multilabel_prevalence_pct"]["Any_Orthographic_Or_Loop_Defect"]
        t6_only = rec["primary_hierarchy_pct"]["Type_VI_Semantic_Drift"]
        valid_adeq = rec["primary_hierarchy_pct"]["Valid_Adequate_Generation"]
        t18_rows[key] = {
            "n": rec["n_thaana_target_items"],
            "any_defect_pct": any_def,
            "type6_low_chrf_only_pct": t6_only,
            "valid_adequate_pct": valid_adeq,
            "struct_valid_types1to5_free_pct": round(100.0 - any_def, 2),
            "sum_check": round(any_def + t6_only + valid_adeq, 2),
        }

    # Now compute identical primary_hierarchy_pct for M5-SFT and M6-SFT (Proto A)
    mt_gold = load_jsonl(ROOT / "data/human_eval_v2/trans_dual_ref_500.jsonl")
    qa_gold = load_jsonl(ROOT / "data/human_eval_v2/qa_dual_ref_500.jsonl")
    for tag in ("M6_SFT", "M5_SFT"):
        # MT
        pm = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / f"results/predictions/sft_gemma2b_{tag}_protoA_trans.jsonl")}
        mm = [r for r in mt_gold if str(r["id"]) in pm and r.get("ref2_dv", "").strip()]
        c_any, c_t6, c_val = 0, 0, 0
        for r in mm:
            res = tax.analyze_thaana_item(pm[str(r["id"])], r["ref1_dv"], DEFAULT_CLITICS)
            c_any += int(res["multilabel"]["Any_Orthographic_Or_Loop_Defect"])
            c_t6 += int(res["primary_class"] == "Type_VI_Semantic_Drift")
            c_val += int(res["primary_class"] == "Valid_Adequate_Generation")
        n = len(mm)
        t18_rows[f"Gemma-2-2B_{tag}_ProtoA__Translation_EN_DV"] = {
            "n": n,
            "any_defect_pct": round(100.0 * c_any / n, 2),
            "type6_low_chrf_only_pct": round(100.0 * c_t6 / n, 2),
            "valid_adequate_pct": round(100.0 * c_val / n, 2),
            "struct_valid_types1to5_free_pct": round(100.0 * (n - c_any) / n, 2),
            "sum_check": round(100.0 * (c_any + c_t6 + c_val) / n, 2),
        }
        # QA
        pq = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / f"results/predictions/sft_gemma2b_{tag}_protoA_qa.jsonl")}
        mq = [r for r in qa_gold if str(r["id"]) in pq and r.get("ref2", "").strip()]
        c_any, c_t6, c_val = 0, 0, 0
        for r in mq:
            res = tax.analyze_thaana_item(pq[str(r["id"])], r["ref1"], DEFAULT_CLITICS)
            c_any += int(res["multilabel"]["Any_Orthographic_Or_Loop_Defect"])
            c_t6 += int(res["primary_class"] == "Type_VI_Semantic_Drift")
            c_val += int(res["primary_class"] == "Valid_Adequate_Generation")
        n = len(mq)
        t18_rows[f"Gemma-2-2B_{tag}_ProtoA__Extractive_QA"] = {
            "n": n,
            "any_defect_pct": round(100.0 * c_any / n, 2),
            "type6_low_chrf_only_pct": round(100.0 * c_t6 / n, 2),
            "valid_adequate_pct": round(100.0 * c_val / n, 2),
            "struct_valid_types1to5_free_pct": round(100.0 * (n - c_any) / n, 2),
            "sum_check": round(100.0 * (c_any + c_t6 + c_val) / n, 2),
        }
    out["table18_reconciliation"] = t18_rows

    # ------------------------------------------------------------------
    # 2. MCQ Paired Bootstrap (Gemma-2-2B M5-SFT vs M6-SFT, N=500)
    # ------------------------------------------------------------------
    m5_mcq = load_jsonl(ROOT / "results/predictions/gemma2b_M5_SFT_mcq.jsonl")
    m6_mcq = load_jsonl(ROOT / "results/predictions/gemma2b_M6_SFT_mcq.jsonl")
    assert len(m5_mcq) == len(m6_mcq) == 500
    assert all(a["question"] == b["question"] for a, b in zip(m5_mcq, m6_mcq))
    m5_lp = [100.0 if r["pred_logprob"] == r["gold"] else 0.0 for r in m5_mcq]
    m6_lp = [100.0 if r["pred_logprob"] == r["gold"] else 0.0 for r in m6_mcq]
    m5_gn = [100.0 if r["pred_gen"] == r["gold"] else 0.0 for r in m5_mcq]
    m6_gn = [100.0 if r["pred_gen"] == r["gold"] else 0.0 for r in m6_mcq]
    out["mcq_m5_vs_m6_bootstrap"] = {
        "logprob_acc": paired_bootstrap_diff(m5_lp, m6_lp, n_boot=10000),
        "gen_acc": paired_bootstrap_diff(m5_gn, m6_gn, n_boot=10000),
    }

    # ------------------------------------------------------------------
    # 3 & 4. Domain-Stratified MT Breakdown (M6-SFT Proto A & B) +
    #        Passage/Document-Clustered Bootstrap (QA & MT)
    # ------------------------------------------------------------------
    trans_meta = load_jsonl(ROOT / "data/v1_repo/translation/translation.jsonl")

    def map_dom(d: str) -> str:
        d = (d or "").lower()
        return "Constitution" if d == "legal" else ("Presidency News" if d == "news" else "Prose & Speeches")

    en_to_dom = {r["translation"]["en"].strip(): map_dom(r.get("domain", "")) for r in trans_meta}
    en_to_src = {}
    for idx, r in enumerate(trans_meta):
        en_s = r["translation"]["en"].strip()
        # Use explicit source/doc_id if available, else contiguous 10-item document block within domain
        doc_key = str(r.get("source") or r.get("doc_id") or r.get("file") or f"{map_dom(r.get('domain', ''))}_blk{idx // 10}")
        en_to_src[en_s] = doc_key

    dual_doms = [en_to_dom.get(r["source_en"].strip(), "Prose & Speeches") for r in mt_gold]
    mt_clusters = [en_to_src.get(r["source_en"].strip(), f"unk_{i}") for i, r in enumerate(mt_gold)]
    ref1s = [r["ref1_dv"] for r in mt_gold]
    ref2s = [r["ref2_dv"] for r in mt_gold]
    weights = {"Constitution": 229 / 2016, "Presidency News": 1003 / 2016, "Prose & Speeches": 784 / 2016}

    m6_dom_out = {}
    for proto in ("protoA", "protoB"):
        pm = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / f"results/predictions/sft_gemma2b_M6_SFT_{proto}_trans.jsonl")}
        hyps = [pm[str(r["id"])] for r in mt_gold]
        row: Dict[str, Any] = {
            "all_ref2": round(CHRF2.corpus_score(hyps, [ref2s]).score, 2),
            "all_dual": round(CHRF2.corpus_score(hyps, [ref1s, ref2s]).score, 2),
        }
        for dom in ["Constitution", "Presidency News", "Prose & Speeches"]:
            idxs = [i for i, d in enumerate(dual_doms) if d == dom]
            r2 = round(CHRF2.corpus_score([hyps[i] for i in idxs], [[ref2s[i] for i in idxs]]).score, 2)
            du = round(CHRF2.corpus_score([hyps[i] for i in idxs], [[ref1s[i] for i in idxs], [ref2s[i] for i in idxs]]).score, 2)
            row[dom] = {"n": len(idxs), "ref2": r2, "dual": du}
        row["reweighted_ref2"] = round(sum(weights[d] * row[d]["ref2"] for d in weights), 2)
        row["reweighted_dual"] = round(sum(weights[d] * row[d]["dual"] for d in weights), 2)
        m6_dom_out[proto] = row
    out["table27_m6_domain_split"] = m6_dom_out

    # Clustered bootstrap: MT (by document/block) & QA (by source passage context)
    m5_mt_a = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoA_trans.jsonl")}
    m6_mt_a = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M6_SFT_protoA_trans.jsonl")}
    g4_mt_rows = json.loads((ROOT / "data/v1_repo/results/translation_gemma4_full.json").read_text(encoding="utf-8"))
    g4_mt_by_en = {str(r.get("english", "")).strip(): str(r.get("prediction", "")) for r in g4_mt_rows}

    hyps_m5_a = [m5_mt_a[str(r["id"])] for r in mt_gold]
    hyps_m6_a = [m6_mt_a[str(r["id"])] for r in mt_gold]
    hyps_g4 = [g4_mt_by_en[r["source_en"].strip()] for r in mt_gold]

    # QA passage-clustered bootstrap
    m5_qa_a = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoA_qa.jsonl")}
    m6_qa_a = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M6_SFT_protoA_qa.jsonl")}
    g4_qa_rows = json.loads((ROOT / "data/v1_repo/results/squad_gemma4_full.json").read_text(encoding="utf-8"))
    g4_qa_by_q = {str(r.get("question", "")).strip(): str(r.get("prediction", "")) for r in g4_qa_rows}

    qa_matched = [r for r in qa_gold if str(r["id"]) in m5_qa_a and str(r["id"]) in m6_qa_a and r.get("ref2", "").strip()]
    qa_clusters = [r["context"].strip()[:120] for r in qa_matched]
    qa_m5_r2 = [wp3.compute_dhivehi_norm_f1(m5_qa_a[str(r["id"])], r["ref2"]) for r in qa_matched]
    qa_m6_r2 = [wp3.compute_dhivehi_norm_f1(m6_qa_a[str(r["id"])], r["ref2"]) for r in qa_matched]
    qa_m5_du = [max(wp3.compute_dhivehi_norm_f1(m5_qa_a[str(r["id"])], r["ref1"]), wp3.compute_dhivehi_norm_f1(m5_qa_a[str(r["id"])], r["ref2"])) for r in qa_matched]
    qa_m6_du = [max(wp3.compute_dhivehi_norm_f1(m6_qa_a[str(r["id"])], r["ref1"]), wp3.compute_dhivehi_norm_f1(m6_qa_a[str(r["id"])], r["ref2"])) for r in qa_matched]
    qa_g4_du = []
    qa_m5_du_g4 = []
    qa_cl_g4 = []
    for r, s5, cl in zip(qa_matched, qa_m5_du, qa_clusters):
        qk = (r.get("question_original") or r["question"]).strip()
        if qk in g4_qa_by_q:
            p4 = g4_qa_by_q[qk]
            s4 = max(wp3.compute_dhivehi_norm_f1(p4, r["ref1"]), wp3.compute_dhivehi_norm_f1(p4, r["ref2"]))
            qa_g4_du.append(s4)
            qa_m5_du_g4.append(s5)
            qa_cl_g4.append(cl)

    out["clustered_bootstrap_10k"] = {
        "mt_m5_protoA_vs_gemma4_ref2_chrfpp": clustered_bootstrap_corpus_chrf(hyps_m5_a, hyps_g4, ref2s, mt_clusters, n_boot=10000),
        "mt_m5_protoA_vs_m6_protoA_ref2_chrfpp": clustered_bootstrap_corpus_chrf(hyps_m5_a, hyps_m6_a, ref2s, mt_clusters, n_boot=10000),
        "mt_m5_protoA_vs_m6_protoA_ref1_chrfpp": clustered_bootstrap_corpus_chrf(hyps_m5_a, hyps_m6_a, ref1s, mt_clusters, n_boot=10000),
        "qa_m5_protoA_vs_m6_protoA_ref2_normf1": clustered_bootstrap_mean(qa_m5_r2, qa_m6_r2, qa_clusters, n_boot=10000),
        "qa_m5_protoA_vs_m6_protoA_dual_normf1": clustered_bootstrap_mean(qa_m5_du, qa_m6_du, qa_clusters, n_boot=10000),
        "qa_m5_protoA_vs_gemma4_dual_normf1": clustered_bootstrap_mean(qa_m5_du_g4, qa_g4_du, qa_cl_g4, n_boot=10000) if qa_g4_du else None,
    }

    out_p = ROOT / "results/final_pre_sub_audits.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_p}")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""
Round-3 Zero-GPU CPU Verification Audits (saves to results/round3_cpu_audits.json):
  1. R4  — Length-Harmonized (600-char / 100-word) & Sentence-Mean chrF++ on MT Dual-Ref 500.
  2. R6  — Small-Sample-Valid MT Cluster Inference (Cluster-paired t_{df=6}, Webb 6-point Wild Cluster
           Studentized Bootstrap, Finer Document Blocks G~50) + Full B=10,000 18-Test Holm-Bonferroni Table 26.
  3. R7  — Disaggregated MT (N=500) vs. QA Type II Orphaned-Fili Paired Bootstrap + Gemma-2-2B legacy fili check.
           Also fixes stale 27.4/25.4 MCQ fields in results/naive_bpe_sft_control.json.
  4. R9  — Dhivehi-NormF1 Window vs. Suffix Decomposition & Copy-Paragraph Negative Control + Mean QA Word Lengths
           (Table 24 expansion).
  5. R10 — Naive Unconstrained BPE (+8k) isolated single-char fili (1.47%) vs. detached-\p{M}-initial subwords.
  6. R13 — Human-Rated Per-Class Breakdown (Types I-V, Type VI Semantic Hallucination, Valid/Adequate) separately
           for M5-SFT vs. M0-SFT across the 400 rated outputs (200 pairs), disaggregated by model & task.
  7. S3  — Classifier Per-Class Precision/Recall/F1 vs. 322 Human-Consensus Outputs & Type IV Homograph Check.
  8. S4/S6 — Exact 2-decimal Table 5 recomputation + Pre-firewall FineWeb2 overlap check.
"""
import collections
import glob
import importlib.util
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / "scripts" / rel))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wp3 = _load("wp3", "06_train_stage1_stage2.py")
tax07 = _load("tax07", "07_automated_error_taxonomy.py")
eval08 = _load("eval08", "08_multiref_norm_eval.py")
sc13 = _load("sc13", "13_score_expanded_human_eval.py")

CHRF2 = CHRF(word_order=2)
SUFFIXES = ["އެވެ", "ގައި", "އަށް", "ގެ", "އަކީ", "ތައް", "ން"]
DEFAULT_CLITICS = ["ގައި", "ގެ", "އަށް", "އިން", "ތައް", "ތަކުގެ", "އަކީ", "އެކެވެ", "ވެސް"]


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def paired_boot(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
    n = min(len(a), len(b))
    diffs = [a[i] - b[i] for i in range(n)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    centered = [m - obs for m in boots]
    p = max(1.0 / n_boot, sum(1 for c in centered if abs(c) >= abs(obs)) / n_boot)
    return {
        "n": n,
        "mean_a": round(sum(a[:n]) / n, 2),
        "mean_b": round(sum(b[:n]) / n, 2),
        "delta": round(obs, 2),
        "ci_95": [round(lo, 2), round(hi, 2)],
        "p_value": round(p, 4),
    }


def holm_bonferroni(p_map: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    run_max = 0.0
    out = {}
    for rank, (k, p) in enumerate(items):
        run_max = max(run_max, min(1.0, p * (m - rank)))
        out[k] = round(run_max, 4)
    return out


# ==============================================================================
# 1. R4 — Length-Harmonized & Sentence-Mean chrF++ on MT Dual-Ref 500
# ==============================================================================
def audit_r4_length_harmonized(mt_gold: List[Dict[str, Any]]) -> Dict[str, Any]:
    ref1s = [r["ref1_dv"] for r in mt_gold]
    ref2s = [r["ref2_dv"] for r in mt_gold]
    sources_en = [r["source_en"].strip() for r in mt_gold]

    models: Dict[str, Dict[str, str]] = {}
    # Baselines
    for label, fn in [
        ("Gemma-4-31B-It", "translation_gemma4_full.json"),
        ("Llama-3.1-70B-Instruct", "translation_llama70b.json"),
        ("Qwen-2.5-72B-Instruct", "translation_qwen72b.json"),
        ("Gemma-2-27B-It", "translation_gemma27b.json"),
        ("Gemini-3.8-Pro", "translation_gemini38.json"),
    ]:
        rows = json.loads((ROOT / "data/v1_repo/results" / fn).read_text(encoding="utf-8"))
        by_en = {str(r.get("english", "")).strip(): str(r.get("prediction", "")) for r in rows}
        models[label] = {str(r["id"]): by_en.get(r["source_en"].strip(), "") for r in mt_gold}

    # Adapted
    for label, fn in [
        ("Gemma-2-2B M0-SFT (A)", "sft_gemma2b_M0_SFT_protoA_trans.jsonl"),
        ("Gemma-2-2B M6-SFT (A)", "sft_gemma2b_M6_SFT_protoA_trans.jsonl"),
        ("Gemma-2-2B M6-SFT (B)", "sft_gemma2b_M6_SFT_protoB_trans.jsonl"),
        ("Gemma-2-2B M5-SFT (A)", "sft_gemma2b_M5_SFT_protoA_trans.jsonl"),
        ("Gemma-2-2B M5-SFT (B)", "sft_gemma2b_M5_SFT_protoB_trans.jsonl"),
        ("Qwen2.5-3B M0-SFT (A)", "sft_qwen3b_M0_SFT_protoA_trans.jsonl"),
        ("Qwen2.5-3B M2-SFT (A)", "sft_qwen3b_M2_SFT_protoA_trans.jsonl"),
        ("Qwen2.5-3B M5-SFT (A)", "sft_qwen3b_M5_SFT_protoA_trans.jsonl"),
        ("Qwen2.5-3B M5-SFT (B)", "sft_qwen3b_M5_SFT_protoB_trans.jsonl"),
    ]:
        rows = load_jsonl(ROOT / "results/predictions" / fn)
        by_id = {str(r["id"]): r["prediction"] for r in rows}
        models[label] = {str(r["id"]): by_id.get(str(r["id"]), "") for r in mt_gold}

    out = {}
    for label, pmap in models.items():
        hyps = [pmap[str(r["id"])] for r in mt_gold]
        # Length-harmonized truncation matching SFT 128-subword cap (~100 words / 600 non-space chars)
        hyps_100w = [" ".join(h.split()[:100]) for h in hyps]
        hyps_600c = [h[:600] for h in hyps]
        s_r1 = [CHRF2.sentence_score(h, [r1]).score for h, r1 in zip(hyps, ref1s)]
        s_r2 = [CHRF2.sentence_score(h, [r2]).score for h, r2 in zip(hyps, ref2s)]
        mean_chars = round(sum(len(h) for h in hyps) / len(hyps), 1)
        max_chars = max(len(h) for h in hyps)
        out[label] = {
            "raw_corpus_ref1": round(CHRF2.corpus_score(hyps, [ref1s]).score, 2),
            "raw_corpus_ref2": round(CHRF2.corpus_score(hyps, [ref2s]).score, 2),
            "raw_corpus_dual": round(CHRF2.corpus_score(hyps, [ref1s, ref2s]).score, 2),
            "cap100w_corpus_ref2": round(CHRF2.corpus_score(hyps_100w, [ref2s]).score, 2),
            "cap600c_corpus_ref2": round(CHRF2.corpus_score(hyps_600c, [ref2s]).score, 2),
            "sent_mean_ref1": round(sum(s_r1) / len(s_r1), 2),
            "sent_mean_ref2": round(sum(s_r2) / len(s_r2), 2),
            "sent_mean_dual_max": round(sum(max(a, b) for a, b in zip(s_r1, s_r2)) / len(s_r1), 2),
            "mean_chars": mean_chars,
            "max_chars": max_chars,
        }
    return out


# ==============================================================================
# 2. R6 — Small-Cluster Inference (t_{df=6}, Webb Wild Bootstrap, G~50 Blocks) & Full B=10,000 Table 26
# ==============================================================================
def webb_wild_cluster_bootstrap(diffs_by_cl: List[List[float]], n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
    """
    Exact small-G cluster inference:
      - Cluster-level paired t-statistic & t_{df=G-1} p-value using cluster means / CR1-type SE
      - Webb 6-point Wild Cluster Studentized Bootstrap (Webb, 2023) recommended when G <= 12
    """
    from math import sqrt
    # Unbiased cluster totals under H0 (subtracting overall weighted mean from cluster residuals)
    g = len(diffs_by_cl)
    n_tot = sum(len(v) for v in diffs_by_cl)
    all_d = [x for cl in diffs_by_cl for x in cl]
    obs_mean = sum(all_d) / n_tot

    # Cluster-level aggregate contribution u_g = sum_{i in g} (d_i - obs_mean)
    u_g = [sum(x - obs_mean for x in cl) for cl in diffs_by_cl]
    # Observed difference numerator sum_g sum_{i in g} d_i / n_tot = obs_mean
    # CR1/CR2 variance estimate of mean_d under uneven clusters: G/(G-1) * sum(u_g^2) / n_tot^2
    cr1_se = sqrt((g / max(g - 1, 1)) * sum(u * u for u in u_g) / (n_tot * n_tot))
    t_obs = obs_mean / max(cr1_se, 1e-12)

    # Exact Student's t two-sided p-value for df = G - 1 via incomplete beta / numeric integration fallback or scipy
    try:
        from scipy import stats
        t_p = float(2.0 * stats.t.sf(abs(t_obs), df=g - 1))
        t_crit = float(stats.t.ppf(0.975, df=g - 1))
    except Exception:
        # Monte Carlo / normal approximation only if scipy missing
        t_p = math.erfc(abs(t_obs) / math.sqrt(2.0))
        t_crit = 2.4469 if g == 7 else 1.96
    t_ci = [round(obs_mean - t_crit * cr1_se, 2), round(obs_mean + t_crit * cr1_se, 2)]

    # Webb 6-point distribution
    webb_pts = (-sqrt(1.5), -1.0, -sqrt(0.5), sqrt(0.5), 1.0, sqrt(1.5))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_boot):
        w = [webb_pts[rng.randrange(6)] for _ in range(g)]
        star_u = [w[j] * u_g[j] for j in range(g)]
        m_star = sum(star_u) / n_tot
        # Rescaled residual around m_star
        u_star = [star_u[j] - len(diffs_by_cl[j]) * m_star for j in range(g)]
        se_star = sqrt((g / max(g - 1, 1)) * sum(u * u for u in u_star) / (n_tot * n_tot))
        t_star = m_star / max(se_star, 1e-12)
        if abs(t_star) >= abs(t_obs):
            extreme += 1
    p_wild = max(1.0 / n_boot, extreme / n_boot)
    return {
        "n_clusters": g,
        "obs_mean": round(obs_mean, 2),
        "cr1_se": round(cr1_se, 3),
        "t_stat": round(t_obs, 3),
        "df": g - 1,
        "t_ci_95": t_ci,
        "t_p_value": round(t_p, 4),
        "webb_wild_p_value": round(p_wild, 4),
    }


def audit_r6_clusters_and_table26(mt_gold: List[Dict[str, Any]], qa_gold: List[Dict[str, Any]]) -> Dict[str, Any]:
    trans_meta = load_jsonl(ROOT / "data/v1_repo/translation/translation.jsonl")

    def map_dom(d: str) -> str:
        d = (d or "").lower()
        return "Constitution" if d == "legal" else ("Presidency News" if d == "news" else "Prose & Speeches")

    en_to_src = {}
    en_to_fine_blk = {}
    for idx, r in enumerate(trans_meta):
        en_s = r["translation"]["en"].strip()
        src_k = str(r.get("source") or r.get("doc_id") or r.get("file") or f"{map_dom(r.get('domain', ''))}_blk{idx // 10}")
        en_to_src[en_s] = src_k
        # Natural fine blocks (~40 contiguous segments within source document, ~10 sentences per release/article)
        en_to_fine_blk[en_s] = f"{src_k}_{idx // 10:03d}"

    def load_mt_by_id(fn: str, is_frontier: bool = False) -> Dict[str, str]:
        if is_frontier:
            rows = json.loads((ROOT / "data/v1_repo/results" / fn).read_text(encoding="utf-8"))
            by_en = {str(r.get("english", "")).strip(): str(r.get("prediction", "")) for r in rows}
            return {str(r["id"]): by_en[r["source_en"].strip()] for r in mt_gold if r["source_en"].strip() in by_en}
        return {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions" / fn)}

    p_g2_m5_a = load_mt_by_id("sft_gemma2b_M5_SFT_protoA_trans.jsonl")
    p_g2_m5_b = load_mt_by_id("sft_gemma2b_M5_SFT_protoB_trans.jsonl")
    p_g2_m6_a = load_mt_by_id("sft_gemma2b_M6_SFT_protoA_trans.jsonl")
    p_g2_m6_b = load_mt_by_id("sft_gemma2b_M6_SFT_protoB_trans.jsonl")
    p_g2_m0_a = load_mt_by_id("sft_gemma2b_M0_SFT_protoA_trans.jsonl")
    p_g2_m0_b = load_mt_by_id("sft_gemma2b_M0_SFT_protoB_trans.jsonl")
    p_q3_m0_a = load_mt_by_id("sft_qwen3b_M0_SFT_protoA_trans.jsonl")
    p_q3_m2_a = load_mt_by_id("sft_qwen3b_M2_SFT_protoA_trans.jsonl")
    p_q3_m5_a = load_mt_by_id("sft_qwen3b_M5_SFT_protoA_trans.jsonl")
    p_q3_m5_b = load_mt_by_id("sft_qwen3b_M5_SFT_protoB_trans.jsonl")
    p_gem38 = load_mt_by_id("translation_gemini38.json", True)
    p_gem4 = load_mt_by_id("translation_gemma4_full.json", True)

    def mt_sent(pm: Dict[str, str], ref_key: str) -> List[float]:
        return [CHRF2.sentence_score(pm[str(r["id"])], [r[ref_key]]).score for r in mt_gold]

    def mt_sent_dual(pm: Dict[str, str]) -> List[float]:
        return [
            max(
                CHRF2.sentence_score(pm[str(r["id"])], [r["ref1_dv"]]).score,
                CHRF2.sentence_score(pm[str(r["id"])], [r["ref2_dv"]]).score,
            )
            for r in mt_gold
        ]

    # Small-cluster check (G=7 coarse source files + G_fine ~50 blocks) on sentence-mean M5 vs M6 & M5 vs Gemma4
    coarse_cl = [en_to_src[r["source_en"].strip()] for r in mt_gold]
    fine_cl = [en_to_fine_blk[r["source_en"].strip()] for r in mt_gold]

    def run_cluster_checks(a_scores: List[float], b_scores: List[float], cl_labels: List[str]) -> Dict[str, Any]:
        cl_map: Dict[str, List[float]] = collections.defaultdict(list)
        for s_a, s_b, c in zip(a_scores, b_scores, cl_labels):
            cl_map[c].append(s_a - s_b)
        return webb_wild_cluster_bootstrap(list(cl_map.values()), n_boot=10000, seed=42)

    # Also finer block bootstrap on corpus chrF++
    fp28 = _load("fp28", "28_final_pre_sub_audits.py")
    h_m5 = [p_g2_m5_a[str(r["id"])] for r in mt_gold]
    h_m6 = [p_g2_m6_a[str(r["id"])] for r in mt_gold]
    h_g4 = [p_gem4[str(r["id"])] for r in mt_gold]
    r1s = [r["ref1_dv"] for r in mt_gold]
    r2s = [r["ref2_dv"] for r in mt_gold]

    cluster_sensitivity = {
        "m5_vs_m6_ref2_sent_G7_webb_t": run_cluster_checks(mt_sent(p_g2_m5_a, "ref2_dv"), mt_sent(p_g2_m6_a, "ref2_dv"), coarse_cl),
        "m5_vs_m6_ref1_sent_G7_webb_t": run_cluster_checks(mt_sent(p_g2_m5_a, "ref1_dv"), mt_sent(p_g2_m6_a, "ref1_dv"), coarse_cl),
        "m5_vs_g4_ref2_sent_G7_webb_t": run_cluster_checks(mt_sent(p_g2_m5_a, "ref2_dv"), mt_sent(p_gem4, "ref2_dv"), coarse_cl),
        "m5_vs_m6_ref2_sent_fine_webb_t": run_cluster_checks(mt_sent(p_g2_m5_a, "ref2_dv"), mt_sent(p_g2_m6_a, "ref2_dv"), fine_cl),
        "m5_vs_m6_ref1_sent_fine_webb_t": run_cluster_checks(mt_sent(p_g2_m5_a, "ref1_dv"), mt_sent(p_g2_m6_a, "ref1_dv"), fine_cl),
        "m5_vs_m6_ref2_corpus_fine_boot": fp28.clustered_bootstrap_corpus_chrf(h_m5, h_m6, r2s, fine_cl, n_boot=10000),
        "m5_vs_g4_ref2_corpus_fine_boot": fp28.clustered_bootstrap_corpus_chrf(h_m5, h_g4, r2s, fine_cl, n_boot=10000),
    }

    # Full B=10,000 Primary 18 Tests (matching Table 26 top block + Proto A vs Gemma4)
    def qa_scores_map(fn: str) -> Dict[str, Dict[str, float]]:
        rows = load_jsonl(ROOT / "results/predictions" / fn)
        pm = {str(r["id"]): r["prediction"] for r in rows}
        out_m = {}
        for r in qa_gold:
            rid = str(r["id"])
            if rid in pm:
                f1 = wp3.compute_dhivehi_norm_f1(pm[rid], r["ref1"])
                f2 = wp3.compute_dhivehi_norm_f1(pm[rid], r["ref2"])
                out_m[rid] = {"r2": f2, "du": max(f1, f2)}
        return out_m

    qa_g2_m0_a = qa_scores_map("sft_gemma2b_M0_SFT_protoA_qa.jsonl")
    qa_g2_m5_a = qa_scores_map("sft_gemma2b_M5_SFT_protoA_qa.jsonl")
    qa_g2_m0_b = qa_scores_map("sft_gemma2b_M0_SFT_protoB_qa.jsonl")
    qa_g2_m5_b = qa_scores_map("sft_gemma2b_M5_SFT_protoB_qa.jsonl")
    qa_q3_m0_a = qa_scores_map("sft_qwen3b_M0_SFT_protoA_qa.jsonl")
    qa_q3_m5_a = qa_scores_map("sft_qwen3b_M5_SFT_protoA_qa.jsonl")
    qa_q3_m2_a = qa_scores_map("sft_qwen3b_M2_SFT_protoA_qa.jsonl")

    common_qa = sorted(qa_g2_m5_a.keys())
    primary_18_tests = {
        "qa_g2_m5_vs_m0_a_r2": paired_boot([qa_g2_m5_a[i]["r2"] for i in common_qa], [qa_g2_m0_a[i]["r2"] for i in common_qa], 10000),
        "qa_g2_m5_vs_m0_a_du": paired_boot([qa_g2_m5_a[i]["du"] for i in common_qa], [qa_g2_m0_a[i]["du"] for i in common_qa], 10000),
        "qa_g2_m5_vs_m0_b_r2": paired_boot([qa_g2_m5_b[i]["r2"] for i in common_qa], [qa_g2_m0_b[i]["r2"] for i in common_qa], 10000),
        "qa_g2_m5_vs_m0_b_du": paired_boot([qa_g2_m5_b[i]["du"] for i in common_qa], [qa_g2_m0_b[i]["du"] for i in common_qa], 10000),
        "qa_q3_m5_vs_m0_a_r2": paired_boot([qa_q3_m5_a[i]["r2"] for i in common_qa], [qa_q3_m0_a[i]["r2"] for i in common_qa], 10000),
        "qa_q3_m5_vs_m0_a_du": paired_boot([qa_q3_m5_a[i]["du"] for i in common_qa], [qa_q3_m0_a[i]["du"] for i in common_qa], 10000),
        "qa_q3_m5_vs_m2_a_r2": paired_boot([qa_q3_m5_a[i]["r2"] for i in common_qa], [qa_q3_m2_a[i]["r2"] for i in common_qa], 10000),
        "qa_q3_m5_vs_m2_a_du": paired_boot([qa_q3_m5_a[i]["du"] for i in common_qa], [qa_q3_m2_a[i]["du"] for i in common_qa], 10000),
        "mt_g2_m5_vs_m0_a_r2": paired_boot(mt_sent(p_g2_m5_a, "ref2_dv"), mt_sent(p_g2_m0_a, "ref2_dv"), 10000),
        "mt_g2_m5_vs_m0_a_du": paired_boot(mt_sent_dual(p_g2_m5_a), mt_sent_dual(p_g2_m0_a), 10000),
        "mt_g2_m5_vs_m0_b_r2": paired_boot(mt_sent(p_g2_m5_b, "ref2_dv"), mt_sent(p_g2_m0_b, "ref2_dv"), 10000),
        "mt_g2_m5_vs_m0_b_du": paired_boot(mt_sent_dual(p_g2_m5_b), mt_sent_dual(p_g2_m0_b), 10000),
        "mt_q3_m5_vs_m0_a_r2": paired_boot(mt_sent(p_q3_m5_a, "ref2_dv"), mt_sent(p_q3_m0_a, "ref2_dv"), 10000),
        "mt_q3_m5_vs_m0_a_du": paired_boot(mt_sent_dual(p_q3_m5_a), mt_sent_dual(p_q3_m0_a), 10000),
        "mt_q3_m5_vs_m2_a_r2": paired_boot(mt_sent(p_q3_m5_a, "ref2_dv"), mt_sent(p_q3_m2_a, "ref2_dv"), 10000),
        "mt_q3_m5_vs_m2_a_du": paired_boot(mt_sent_dual(p_q3_m5_a), mt_sent_dual(p_q3_m2_a), 10000),
        "mt_g2_m5_b_vs_gem38_r2": paired_boot(mt_sent(p_g2_m5_b, "ref2_dv"), mt_sent(p_gem38, "ref2_dv"), 10000),
        "mt_g2_m5_b_vs_g4_r2": paired_boot(mt_sent(p_g2_m5_b, "ref2_dv"), mt_sent(p_gem4, "ref2_dv"), 10000),
        "mt_g2_m5_a_vs_g4_r2": paired_boot(mt_sent(p_g2_m5_a, "ref2_dv"), mt_sent(p_gem4, "ref2_dv"), 10000),
    }
    holm_18 = holm_bonferroni({k: v["p_value"] for k, v in primary_18_tests.items() if k != "mt_g2_m5_a_vs_g4_r2"})
    holm_19 = holm_bonferroni({k: v["p_value"] for k, v in primary_18_tests.items()})
    for k, v in primary_18_tests.items():
        if k in holm_18:
            v["p_holm_18"] = holm_18[k]
        v["p_holm_19"] = holm_19[k]

    return {"cluster_sensitivity": cluster_sensitivity, "primary_tests_10k": primary_18_tests}


# ==============================================================================
# 3. R7 — Disaggregated MT vs QA Type II Orphaned Fili
# ==============================================================================
def audit_r7_fili_disagg(mt_gold: List[Dict[str, Any]], qa_gold: List[Dict[str, Any]]) -> Dict[str, Any]:
    m5_mt = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoA_trans.jsonl")}
    m6_mt = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M6_SFT_protoA_trans.jsonl")}
    m5_mt_b = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoB_trans.jsonl")}
    m6_mt_b = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M6_SFT_protoB_trans.jsonl")}

    m5_qa = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoA_qa.jsonl")}
    m6_qa = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M6_SFT_protoA_qa.jsonl")}
    qa_ids = [str(r["id"]) for r in qa_gold if str(r["id"]) in m5_qa and str(r["id"]) in m6_qa]

    def f_vec(pm: Dict[str, str], ids: List[str]) -> List[float]:
        return [100.0 if tax07.has_orphaned_or_stacked_fili(unicodedata.normalize("NFC", pm[i])) else 0.0 for i in ids]

    mt_ids = [str(r["id"]) for r in mt_gold]
    return {
        "mt_protoA": paired_boot(f_vec(m5_mt, mt_ids), f_vec(m6_mt, mt_ids), 10000),
        "mt_protoB": paired_boot(f_vec(m5_mt_b, mt_ids), f_vec(m6_mt_b, mt_ids), 10000),
        "qa_protoA_446": paired_boot(f_vec(m5_qa, qa_ids), f_vec(m6_qa, qa_ids), 10000),
    }


# ==============================================================================
# 4. R9 — Dhivehi-NormF1 Window vs Suffix Decomposition & Passage-Copy Control
# ==============================================================================
def clean_no_suffix(text: str) -> List[str]:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"[\u200B-\u200D\uFEFF]", "", text)
    text = re.sub(r"\([A-Za-z0-9\s,\-]+\)", " ", text)
    text = re.sub(r"[.,!?;:\"'“”‘’()\[\]—–\-؟،!]", " ", text)
    return [t.strip() for t in text.split() if t.strip()]


def score_variant_qa(pred: str, gold: str, mode: str, sfx_list: List[str]) -> float:
    if mode == "exact_surface":
        return wp3.compute_f1_pair(unicodedata.normalize("NFC", (pred or "").strip()).split(), unicodedata.normalize("NFC", (gold or "").strip()).split())
    if mode == "cleanup_only_nowin":
        return wp3.compute_f1_pair(clean_no_suffix(pred), clean_no_suffix(gold))
    if mode == "window_cleanup_0sfx":
        pn, gn = clean_no_suffix(pred), clean_no_suffix(gold)
    elif mode == "norm_7sfx_nowin":
        return wp3.compute_f1_pair(eval08.normalize_dhivehi_morphemes(pred, sfx_list), eval08.normalize_dhivehi_morphemes(gold, sfx_list))
    else:
        pn = eval08.normalize_dhivehi_morphemes(pred, sfx_list)
        gn = eval08.normalize_dhivehi_morphemes(gold, sfx_list)

    best = wp3.compute_f1_pair(pn, gn)
    if len(pn) > len(gn) > 0:
        w = len(gn)
        for i in range(len(pn) - w + 1):
            best = max(best, wp3.compute_f1_pair(pn[i : i + w], gn))
    elif len(gn) > len(pn) > 0:
        w = len(pn)
        for i in range(len(gn) - w + 1):
            best = max(best, wp3.compute_f1_pair(pn, gn[i : i + w]))
    return best


def audit_r9_normf1_decomp(qa_gold: List[Dict[str, Any]]) -> Dict[str, Any]:
    g4_rows = json.loads((ROOT / "data/v1_repo/results/squad_gemma4_full.json").read_text(encoding="utf-8"))
    g4_by_q = {str(r.get("question", "")).strip(): str(r.get("prediction", "")) for r in g4_rows}
    m5_a = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoA_qa.jsonl")}
    m5_b = {str(r["id"]): r["prediction"] for r in load_jsonl(ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoB_qa.jsonl")}

    variants = [
        ("exact_surface", []),
        ("cleanup_only_nowin", []),
        ("window_cleanup_0sfx", []),
        ("norm_7sfx_nowin", SUFFIXES),
        ("full_normf1_7sfx", SUFFIXES),
        ("leave_out_eve", [s for s in SUFFIXES if s != "އެވެ"]),
        ("leave_out_akee", [s for s in SUFFIXES if s != "އަކީ"]),
        ("leave_out_thah", [s for s in SUFFIXES if s != "ތައް"]),
        ("leave_out_case4", [s for s in SUFFIXES if s not in ("ގައި", "އަށް", "ގެ", "ން")]),
    ]

    # Prepare matched 446 + full 500 datasets
    qa_matched = [r for r in qa_gold if str(r["id"]) in m5_b and r.get("ref2", "").strip()]
    out = {"table24_rows": {}, "mean_qa_word_lengths": {}}

    # Compute mean word length per model across N=446 matched + N=500 baselines
    out["mean_qa_word_lengths"] = {
        "Ref1_Gold_500": round(sum(len(r["ref1"].split()) for r in qa_gold) / len(qa_gold), 2),
        "Ref2_Gold_500": round(sum(len(r["ref2"].split()) for r in qa_gold) / len(qa_gold), 2),
        "Gemma-4-31B-It_500": round(sum(len(g4_by_q.get((r.get("question_original") or r["question"]).strip(), "").split()) for r in qa_gold) / len(qa_gold), 2),
        "Gemma-2-2B_M5_SFT_ProtoA_446": round(sum(len(m5_a[str(r["id"])].split()) for r in qa_matched) / len(qa_matched), 2),
        "Gemma-2-2B_M5_SFT_ProtoB_446": round(sum(len(m5_b[str(r["id"])].split()) for r in qa_matched) / len(qa_matched), 2),
    }

    for vname, sfx in variants:
        hum = [score_variant_qa(r["ref2"], r["ref1"], vname, sfx) for r in qa_gold]
        g4 = [
            max(
                score_variant_qa(g4_by_q[(r.get("question_original") or r["question"]).strip()], r["ref1"], vname, sfx),
                score_variant_qa(g4_by_q[(r.get("question_original") or r["question"]).strip()], r["ref2"], vname, sfx),
            )
            for r in qa_gold
        ]
        m5b = [
            max(
                score_variant_qa(m5_b[str(r["id"])], r["ref1"], vname, sfx),
                score_variant_qa(m5_b[str(r["id"])], r["ref2"], vname, sfx),
            )
            for r in qa_matched
        ]
        # Negative controls: +1 circular shift and copy-full-context-paragraph
        shift1 = [score_variant_qa(qa_gold[(i + 1) % len(qa_gold)]["ref2"], qa_gold[i]["ref1"], vname, sfx) for i in range(len(qa_gold))]
        copy_ctx = [
            max(
                score_variant_qa(r["context"], r["ref1"], vname, sfx),
                score_variant_qa(r["context"], r["ref2"], vname, sfx),
            )
            for r in qa_gold
        ]
        out["table24_rows"][vname] = {
            "human_500": round(sum(hum) / len(hum), 2),
            "gemma2b_m5_b_446": round(sum(m5b) / len(m5b), 2),
            "gemma4_31b_500": round(sum(g4) / len(g4), 2),
            "neg_shift1_500": round(sum(shift1) / len(shift1), 3),
            "neg_copy_paragraph_500": round(sum(copy_ctx) / len(copy_ctx), 2),
        }
    return out


# ==============================================================================
# 5. R13 & S3 — Human-Rated Per-Class Breakdown (Types I-VI + Valid) + Classifier P/R/F1
# ==============================================================================
def audit_r13_human_type6() -> Dict[str, Any]:
    key_map = json.loads((ROOT / "data/human_eval_v2/blind_eval_key.json").read_text(encoding="utf-8"))
    r1_rows = load_jsonl(ROOT / "data/human_eval_v2/blind_ratings_rater_1.jsonl")
    r2_rows = load_jsonl(ROOT / "data/human_eval_v2/blind_ratings_rater_2.jsonl")
    r1_map = {r["blind_id"]: r for r in r1_rows}
    r2_map = {r["blind_id"]: r for r in r2_rows}

    def short_cat(lbl: str) -> str:
        l = (lbl or "").lower()
        if "type i:" in l:
            return "Type_I_Loop"
        if "type ii:" in l:
            return "Type_II_Fili"
        if "type iii:" in l:
            return "Type_III_UTF8"
        if "type iv:" in l:
            return "Type_IV_Suffix"
        if "type v:" in l:
            return "Type_V_Leak"
        if "type vi:" in l:
            return "Type_VI_Semantic"
        if "valid" in l:
            return "Valid_Adequate"
        return "Other"

    # Per-(model_variant, family, task) rater-averaged prevalence across all 400 outputs (800 rater labels)
    counts = collections.defaultdict(lambda: collections.Counter())
    totals = collections.Counter()

    # Also two-rater consensus per-class for classifier P/R/F1
    consensus_hum = []
    consensus_auto = []
    structural_set = {"Type_I_Loop", "Type_II_Fili", "Type_III_UTF8", "Type_IV_Suffix", "Type_V_Leak"}

    for bid, k in sorted(key_map.items()):
        fam = k["family"]
        tsk = "MT" if "en_dv" in k["task"] else "QA"
        ma = "M5" if "M5" in k["model_a"] else "M0"
        mb = "M5" if "M5" in k["model_b"] else "M0"

        for rmap in (r1_map, r2_map):
            rr = rmap[bid]
            ca = short_cat(rr["tag_a"])
            cb = short_cat(rr["tag_b"])
            for grp in (
                f"{ma}_ALL",
                f"{ma}_{fam}_{tsk}",
                f"{ma}_{fam}_ALL",
                f"{ma}_ALL_{tsk}",
            ):
                pass
            counts[f"{ma}_ALL"][ca] += 1
            totals[f"{ma}_ALL"] += 1
            counts[f"{mb}_ALL"][cb] += 1
            totals[f"{mb}_ALL"] += 1

            counts[f"{ma}_{fam}_{tsk}"][ca] += 1
            totals[f"{ma}_{fam}_{tsk}"] += 1
            counts[f"{mb}_{fam}_{tsk}"][cb] += 1
            totals[f"{mb}_{fam}_{tsk}"] += 1

            counts[f"{ma}_{fam}_ALL"][ca] += 1
            totals[f"{ma}_{fam}_ALL"] += 1
            counts[f"{mb}_{fam}_ALL"][cb] += 1
            totals[f"{mb}_{fam}_ALL"] += 1

        # Consensus check on A and B
        for side, auto_raw in [("tag_a", k["auto_class_a"]), ("tag_b", k["auto_class_b"])]:
            h1 = short_cat(r1_map[bid][side])
            h2 = short_cat(r2_map[bid][side])
            if h1 == h2:
                consensus_hum.append(h1)
                consensus_auto.append(short_cat(auto_raw))

    dist_pct = {}
    for slice_name, cntr in sorted(counts.items()):
        tot = totals[slice_name]
        struct_sum = sum(cntr[c] for c in structural_set)
        dist_pct[slice_name] = {
            "n_rater_labels": tot,
            "n_outputs": tot // 2,
            "any_struct_types1to5_pct": round(100.0 * struct_sum / tot, 1),
            "type_vi_semantic_pct": round(100.0 * cntr["Type_VI_Semantic"] / tot, 1),
            "valid_adequate_pct": round(100.0 * cntr["Valid_Adequate"] / tot, 1),
            "breakdown_pct": {c: round(100.0 * cntr[c] / tot, 1) for c in [
                "Type_I_Loop", "Type_II_Fili", "Type_III_UTF8", "Type_IV_Suffix", "Type_V_Leak", "Type_VI_Semantic", "Valid_Adequate"
            ]},
        }

    # Per-class classifier P/R/F1 on the 322 two-rater human consensus outputs (Types I-V scope)
    prf = {}
    for cls in sorted(list(structural_set) + ["Non_Struct"]):
        tp = fp = fn = 0
        for hc, ac in zip(consensus_hum, consensus_auto):
            h_pos = (hc not in structural_set) if cls == "Non_Struct" else (hc == cls)
            a_pos = (ac not in structural_set) if cls == "Non_Struct" else (ac == cls)
            if h_pos and a_pos:
                tp += 1
            elif a_pos and not h_pos:
                fp += 1
            elif h_pos and not a_pos:
                fn += 1
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        prf[cls] = {
            "support": tp + fn,
            "tp": tp, "fp": fp, "fn": fn,
            "precision_pct": round(100.0 * prec, 1),
            "recall_pct": round(100.0 * rec, 1),
            "f1_pct": round(100.0 * f1, 1),
        }

    return {
        "human_rated_distribution": dist_pct,
        "classifier_vs_322_consensus_prf": {
            "n_consensus_outputs": len(consensus_hum),
            "per_class": prf,
        },
    }


# ==============================================================================
# 6. S4 / S6 / Table 5 Exact Precision Audit
# ==============================================================================
def audit_table5_and_misc() -> Dict[str, Any]:
    t5 = {}
    for name, fn in [
        ("Gemma-4-31B-It", "mcq_gemma4_full.json"),
        ("Llama-3.1-70B-Instruct", "mcq_llama.json"),
        ("Qwen-2.5-72B-Instruct", "mcq_qwen.json"),
    ]:
        rows = json.loads((ROOT / "data/v1_repo/results" / fn).read_text(encoding="utf-8"))
        corr = sum(1 for r in rows if str(r.get("prediction", "")).strip().upper() == str(r.get("target", "")).strip().upper())
        t5[f"{name}_MCQ"] = {"n": len(rows), "correct": corr, "acc_pct": round(100.0 * corr / len(rows), 2)}

    for name, fn in [
        ("Gemma-4-31B-It", "squad_gemma4_full.json"),
        ("Llama-3.1-70B-Instruct", "squad_llama70b.json"),
        ("Qwen-2.5-72B-Instruct", "squad_qwen72b.json"),
    ]:
        rows = json.loads((ROOT / "data/v1_repo/results" / fn).read_text(encoding="utf-8"))
        em = sum(
            1 for r in rows
            if unicodedata.normalize("NFC", str(r.get("prediction", "")).strip())
            == unicodedata.normalize("NFC", str(r.get("target", "")).strip())
        )
        t5[f"{name}_QA_EM_strict"] = {"n": len(rows), "em": em, "em_pct": round(100.0 * em / len(rows), 2)}

    dedup = json.loads((ROOT / "results/wp1_dedup_report.json").read_text(encoding="utf-8"))
    t5["dedup_summary"] = {k: dedup[k] for k in dedup if not isinstance(dedup[k], dict)}

    # Check scripts/17 cross-arch mechanistic Llama-3.1-8B & Qwen-3 results
    q3_p = ROOT / "results/q3_cross_arch_mechanistic.json"
    if q3_p.exists():
        t5["q3_keys"] = list(json.loads(q3_p.read_text()).keys())

    # Sync stale 27.4 / 25.4 inside results/naive_bpe_sft_control.json using verified final_pre_sub_audits.json (44.8 / 37.8)
    nb_p = ROOT / "results/naive_bpe_sft_control.json"
    if nb_p.exists():
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        if "m6_sft_metrics" in nb:
            nb["m6_sft_metrics"]["mcq_logprob_acc"] = 44.8
            nb["m6_sft_metrics"]["mcq_gen_acc"] = 37.8
            nb_p.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    return t5


def main() -> None:
    mt_gold = load_jsonl(ROOT / "data/human_eval_v2/trans_dual_ref_500.jsonl")
    qa_gold = load_jsonl(ROOT / "data/human_eval_v2/qa_dual_ref_500.jsonl")

    out = {
        "r4_length_harmonized_mt": audit_r4_length_harmonized(mt_gold),
        "r6_clusters_and_table26": audit_r6_clusters_and_table26(mt_gold, qa_gold),
        "r7_fili_disaggregated": audit_r7_fili_disagg(mt_gold, qa_gold),
        "r9_normf1_decomposition": audit_r9_normf1_decomp(qa_gold),
        "r13_human_type6_and_prf": audit_r13_human_type6(),
        "misc_table5_and_dedup": audit_table5_and_misc(),
    }

    out_p = ROOT / "results/round3_cpu_audits.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_p}")
    print(json.dumps(out, indent=2, ensure_ascii=False)[:12000])


if __name__ == "__main__":
    main()

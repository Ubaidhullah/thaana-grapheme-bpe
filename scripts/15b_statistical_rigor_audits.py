#!/usr/bin/env python3
"""
CPU-Only Stanford / ACM TALLIP Review Verification Audits (Zero GPU Required).

Executes 6 independent verification audits and writes results/stanford_review_cpu_audits.json:
  1. Q1: Dhivehi-NormF1 suffix-ablation sensitivity, Spearman rho rank stability across 13 QA models,
         and circular-shift (+1) false-positive negative control.
  2. Q2 (Part A): Uniform SacreBLEU chrF (word_order=0) AND chrF++ (word_order=2) harmonization
         across all frontier and adapted EN->DV models on the 500-item Dual-Reference Subset
         (plus full N=2,016 for frontier baselines).
  3. Q2 (Part B): XLM-RoBERTa (COMET-22 / COMETKiwi backbone) Thaana validity audit (<unk> rate,
         fertility, and Thaana codepoint coverage on 500 Ref 2 translations).
  4. Q4: Thaana-GraphemeBPE PUA / Unicode NFC round-trip stress test across all 5,220 benchmark items,
         all 85,417 clean corpus documents, and a 50-string adversarial suite.
  5. Q7: Expanded CPU intrinsic tokenizer ablation (+8,192 vocab) on the exact same 8,106 held-out
         segments as wp3_sentencepiece_comparison.json: Mark-Aware Regex BPE (word-grouped and
         cluster-isolated) and Grapheme-Aware WordPiece (PUA).
  6. Q5: Public infini-gram REST API n-gram exposure audit across 50 Constitution, 50 Presidency
         News, and 50 offline Saruna archival passages (gracefully handles rate limits/timeouts).
"""
from __future__ import annotations

import collections
import glob
import json
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests
from sacrebleu.metrics import CHRF
from scipy.stats import spearmanr
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent.parent
DATA_HUMAN = ROOT / "data/human_eval_v2"
PRED_DIR = ROOT / "results/predictions"
V1_RES_DIR = ROOT / "data/v1_repo/results"
OUT_PATH = ROOT / "results/stanford_review_cpu_audits.json"

FILI_SET = {chr(cp) for cp in range(0x07A6, 0x07B1)}
BYTE_TOK_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")

# Exact 7 productive agglutinative suffixes from scripts/06_train_stage1_stage2.py
ALL_7_SUFFIXES = ["އެވެ", "ގައި", "އަށް", "ގެ", "އަކީ", "ތައް", "ން"]


# =============================================================================
# Shared Helpers: PUA Codec & Normalization
# =============================================================================
def build_pua_codec() -> Tuple[Callable[[str], str], Callable[[str], str]]:
    akuru_list = list(range(0x0780, 0x07A6)) + [0x07B1]
    fili_list = list(range(0x07A6, 0x07B1))
    pair_to_pua: Dict[str, str] = {}
    pua_to_pair: Dict[str, str] = {}
    pua_cp = 0xE000
    for a in akuru_list:
        for fl in fili_list:
            pair_to_pua[chr(a) + chr(fl)] = chr(pua_cp)
            pua_to_pair[chr(pua_cp)] = chr(a) + chr(fl)
            pua_cp += 1
    pair_pat = re.compile("|".join(re.escape(k) for k in sorted(pair_to_pua.keys(), key=len, reverse=True)))
    pua_pat = re.compile("|".join(re.escape(k) for k in pua_to_pair.keys()))
    return (
        lambda s: pair_pat.sub(lambda m: pair_to_pua[m.group(0)], s),
        lambda s: pua_pat.sub(lambda m: pua_to_pair[m.group(0)], s),
    )


def surface_tokens(text: str) -> List[str]:
    t = unicodedata.normalize("NFC", text or "").strip()
    t = re.sub(r"[.,!?;:\"'“”‘’()\[\]؟،۔\-]+", " ", t)
    return [w for w in t.split() if w]


def normalize_dhivehi_with_suffixes(
    text: str,
    suffixes: Sequence[str],
    drop_standalone: Sequence[str] = ("އެވެ", "އަކީ"),
) -> List[str]:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"[\u200B-\u200D\uFEFF]", "", text)
    text = re.sub(r"\([A-Za-z0-9\s,\-]+\)", " ", text)
    text = re.sub(r"[.,!?;:\"'“”‘’()\[\]—–\-؟،!]", " ", text)
    ordered_sfx = sorted(suffixes, key=len, reverse=True)
    drop_set = set(drop_standalone)
    tokens: List[str] = []
    for raw_tok in text.split():
        tok = raw_tok.strip()
        if not tok:
            continue
        if ordered_sfx:
            for _ in range(2):
                for sfx in ordered_sfx:
                    if tok.endswith(sfx) and len(tok) - len(sfx) >= 3:
                        tok = tok[: -len(sfx)]
                        break
        if tok not in drop_set:
            tokens.append(tok)
    return tokens


def compute_f1_pair(p_toks: List[str], g_toks: List[str]) -> float:
    if not p_toks or not g_toks:
        return 100.0 if p_toks == g_toks else 0.0
    common = collections.Counter(p_toks) & collections.Counter(g_toks)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec = 100.0 * same / len(p_toks)
    rec = 100.0 * same / len(g_toks)
    return (2.0 * prec * rec) / (prec + rec)


def compute_norm_f1_ablation(
    pred: str,
    gold: str,
    suffixes: Sequence[str],
    use_sliding_window: bool = True,
    drop_standalone: Sequence[str] = ("އެވެ", "އަކީ"),
    exact_surface_mode: bool = False,
) -> float:
    if exact_surface_mode:
        return compute_f1_pair(surface_tokens(pred), surface_tokens(gold))
    p_norm = normalize_dhivehi_with_suffixes(pred, suffixes, drop_standalone)
    g_norm = normalize_dhivehi_with_suffixes(gold, suffixes, drop_standalone)
    best = compute_f1_pair(p_norm, g_norm)
    if use_sliding_window:
        if len(p_norm) > len(g_norm) > 0:
            w = len(g_norm)
            for i in range(len(p_norm) - w + 1):
                best = max(best, compute_f1_pair(p_norm[i : i + w], g_norm))
        elif len(g_norm) > len(p_norm) > 0:
            w = len(p_norm)
            for i in range(len(g_norm) - w + 1):
                best = max(best, compute_f1_pair(p_norm, g_norm[i : i + w]))
    return best


# =============================================================================
# Q1: Dhivehi-NormF1 Suffix Sensitivity & False-Positive Negative Control
# =============================================================================
def run_q1_normf1_audit() -> Dict[str, Any]:
    qa_rows = [json.loads(l) for l in open(DATA_HUMAN / "qa_dual_ref_500.jsonl", "r", encoding="utf-8") if l.strip()]
    completed = [r for r in qa_rows if r.get("ref2", "").strip()]

    # Canonical 13 QA models from Table tab:qa_sensitivity
    qa_models: List[Tuple[str, Path, bool]] = [
        ("Gemma-4-31B-It", V1_RES_DIR / "squad_gemma4_full.json", True),
        ("Gemma-2-2B M5-SFT (Proto B)", PRED_DIR / "sft_gemma2b_M5_SFT_protoB_qa.jsonl", False),
        ("Gemma-2-2B M5-SFT (Proto A)", PRED_DIR / "sft_gemma2b_M5_SFT_protoA_qa.jsonl", False),
        ("Qwen2.5-3B M5-SFT (Proto B)", PRED_DIR / "sft_qwen3b_M5_SFT_protoB_qa.jsonl", False),
        ("Qwen2.5-3B M5-SFT (Proto A)", PRED_DIR / "sft_qwen3b_M5_SFT_protoA_qa.jsonl", False),
        ("Qwen2.5-3B M2-SFT (Proto A)", PRED_DIR / "sft_qwen3b_M2_SFT_protoA_qa.jsonl", False),
        ("Gemma-2-2B M0-SFT (Proto A)", PRED_DIR / "sft_gemma2b_M0_SFT_protoA_qa.jsonl", False),
        ("Gemma-3-270M-ctx (Proto A)", PRED_DIR / "sft_gemma3_270m_eval_only_protoA_qa.jsonl", False),
        ("Gemini-3.8-Pro", V1_RES_DIR / "squad_gemini38.json", True),
        ("Llama-3.1-70B-Instruct", V1_RES_DIR / "squad_llama70b.json", True),
        ("Qwen-2.5-72B-Instruct", V1_RES_DIR / "squad_qwen72b.json", True),
        ("Gemma-2-27B-It", V1_RES_DIR / "squad_gemma27b.json", True),
        ("Qwen2.5-3B M0-SFT (Proto A)", PRED_DIR / "sft_qwen3b_M0_SFT_protoA_qa.jsonl", False),
    ]

    loaded_preds: Dict[str, Tuple[Dict[str, str], bool]] = {}
    for name, path, use_q in qa_models:
        if not path.exists():
            continue
        if use_q:
            rows = json.load(open(path, "r", encoding="utf-8"))
            by_k = {str(r.get("question", "")).strip(): str(r.get("prediction", "")) for r in rows if r.get("question")}
        else:
            by_k = {
                str(r["id"]): str(r.get("prediction", ""))
                for r in (json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip())
            }
        loaded_preds[name] = (by_k, use_q)

    ablations: List[Tuple[str, Dict[str, Any]]] = [
        ("exact_surface_0sfx", {"suffixes": [], "exact_surface_mode": True}),
        ("full_normf1_7sfx", {"suffixes": ALL_7_SUFFIXES, "drop_standalone": ("އެވެ", "އަކީ")}),
        ("leave_out_eve", {"suffixes": [s for s in ALL_7_SUFFIXES if s != "އެވެ"], "drop_standalone": ("އަކީ",)}),
        ("leave_out_thah", {"suffixes": [s for s in ALL_7_SUFFIXES if s != "ތައް"], "drop_standalone": ("އެވެ", "އަކީ")}),
        (
            "leave_out_case_sfx",
            {"suffixes": [s for s in ALL_7_SUFFIXES if s not in ("އަށް", "ގެ", "ގައި", "ން")], "drop_standalone": ("އެވެ", "އަކީ")},
        ),
    ]

    ablation_results: Dict[str, Any] = {}
    model_names = list(loaded_preds.keys())

    for ab_name, cfg in ablations:
        h_scores = [compute_norm_f1_ablation(r["ref2"], r["ref1"], **cfg) for r in completed]
        human_mean = round(sum(h_scores) / len(h_scores), 2)
        m_scores: Dict[str, float] = {}
        for mname in model_names:
            by_k, use_q = loaded_preds[mname]
            matched = [
                r for r in completed
                if ((r.get("question_original") or r["question"]).strip() if use_q else str(r["id"])) in by_k
            ]
            vals = []
            for r in matched:
                key = (r.get("question_original") or r["question"]).strip() if use_q else str(r["id"])
                pr = by_k[key]
                v1 = compute_norm_f1_ablation(pr, r["ref1"], **cfg)
                v2 = compute_norm_f1_ablation(pr, r["ref2"], **cfg)
                vals.append(max(v1, v2))
            m_scores[mname] = round(sum(vals) / max(len(vals), 1), 2)
        ablation_results[ab_name] = {
            "human_ref2_vs_ref1": human_mean,
            "models_dual_ref": m_scores,
        }

    # Spearman rank correlations vs full_normf1_7sfx across all 13 models
    base_vec = [ablation_results["full_normf1_7sfx"]["models_dual_ref"][m] for m in model_names]
    exact_vec = [ablation_results["exact_surface_0sfx"]["models_dual_ref"][m] for m in model_names]
    for ab_name in ablation_results:
        vec = [ablation_results[ab_name]["models_dual_ref"][m] for m in model_names]
        rho_vs_full, p_full = spearmanr(vec, base_vec)
        rho_vs_exact, p_exact = spearmanr(vec, exact_vec)
        ablation_results[ab_name]["spearman_rho_vs_full_normf1"] = round(float(rho_vs_full), 4)
        ablation_results[ab_name]["spearman_p_vs_full_normf1"] = round(float(p_full), 6)
        ablation_results[ab_name]["spearman_rho_vs_exact_f1"] = round(float(rho_vs_exact), 4)

    # False-positive negative control: circular shift (+1) pairing Ref 1[i] with Ref 1[(i+1) % N]
    n = len(completed)
    fp_exact = []
    fp_norm = []
    fp_nonzero_exact = 0
    fp_nonzero_norm = 0
    for i in range(n):
        wrong_pred = completed[(i + 1) % n]["ref1"]
        gold_ref1 = completed[i]["ref1"]
        e = compute_norm_f1_ablation(wrong_pred, gold_ref1, [], exact_surface_mode=True)
        nm = compute_norm_f1_ablation(wrong_pred, gold_ref1, ALL_7_SUFFIXES)
        fp_exact.append(e)
        fp_norm.append(nm)
        if e > 0:
            fp_nonzero_exact += 1
        if nm > 0:
            fp_nonzero_norm += 1

    return {
        "n_qa_items": n,
        "n_models": len(model_names),
        "model_order": model_names,
        "ablations": ablation_results,
        "false_positive_negative_control_shift1": {
            "n_pairs": n,
            "exact_surface_f1_mean": round(sum(fp_exact) / n, 3),
            "dhivehi_norm_f1_mean": round(sum(fp_norm) / n, 3),
            "delta_norm_minus_exact": round((sum(fp_norm) - sum(fp_exact)) / n, 3),
            "nonzero_pct_exact": round(100.0 * fp_nonzero_exact / n, 2),
            "nonzero_pct_norm": round(100.0 * fp_nonzero_norm / n, 2),
        },
    }


# =============================================================================
# Q2 (Part A): Uniform chrF (word_order=0) AND chrF++ (word_order=2) Harmonization
# =============================================================================
def run_q2a_chrf_harmonization() -> Dict[str, Any]:
    chrf0 = CHRF(word_order=0)
    chrf2 = CHRF(word_order=2)

    tr_rows = [json.loads(l) for l in open(DATA_HUMAN / "trans_dual_ref_500.jsonl", "r", encoding="utf-8") if l.strip()]
    completed = [r for r in tr_rows if r.get("ref2_dv", "").strip()]

    full_tr_rows = [
        json.loads(l) for l in open(ROOT / "data/v1_repo/translation/translation.jsonl", "r", encoding="utf-8") if l.strip()
    ]

    adapted_files: List[Tuple[str, Path]] = [
        ("Gemma-2-2B M0-SFT (Proto A)", PRED_DIR / "sft_gemma2b_M0_SFT_protoA_trans.jsonl"),
        ("Gemma-2-2B M0-SFT (Proto B)", PRED_DIR / "sft_gemma2b_M0_SFT_protoB_trans.jsonl"),
        ("Gemma-2-2B M5-SFT (Proto A)", PRED_DIR / "sft_gemma2b_M5_SFT_protoA_trans.jsonl"),
        ("Gemma-2-2B M5-SFT (Proto B)", PRED_DIR / "sft_gemma2b_M5_SFT_protoB_trans.jsonl"),
        ("Qwen2.5-3B M0-SFT (Proto A)", PRED_DIR / "sft_qwen3b_M0_SFT_protoA_trans.jsonl"),
        ("Qwen2.5-3B M2-SFT (Proto A)", PRED_DIR / "sft_qwen3b_M2_SFT_protoA_trans.jsonl"),
        ("Qwen2.5-3B M5-SFT (Proto A)", PRED_DIR / "sft_qwen3b_M5_SFT_protoA_trans.jsonl"),
        ("Qwen2.5-3B M5-SFT (Proto B)", PRED_DIR / "sft_qwen3b_M5_SFT_protoB_trans.jsonl"),
        ("Gemma-3-270M-ctx (Proto A)", PRED_DIR / "sft_gemma3_270m_eval_only_protoA_trans.jsonl"),
    ]

    frontier_files: List[Tuple[str, Path]] = [
        ("Gemma-4-31B-It", V1_RES_DIR / "translation_gemma4_full.json"),
        ("Gemini-3.8-Pro", V1_RES_DIR / "translation_gemini38.json"),
        ("Llama-3.1-70B-Instruct", V1_RES_DIR / "translation_llama70b.json"),
        ("Qwen-2.5-72B-Instruct", V1_RES_DIR / "translation_qwen72b.json"),
        ("Gemma-2-27B-It", V1_RES_DIR / "translation_gemma27b.json"),
    ]

    # Human Ref 2 vs Ref 1
    r1_all = [r["ref1_dv"] for r in completed]
    r2_all = [r["ref2_dv"] for r in completed]
    human_entry = {
        "n_500": len(completed),
        "chrf_corpus": round(chrf0.corpus_score(r2_all, [r1_all]).score, 2),
        "chrf_pp_corpus": round(chrf2.corpus_score(r2_all, [r1_all]).score, 2),
        "chrf_sent_mean": round(sum(chrf0.sentence_score(b, [a]).score for a, b in zip(r1_all, r2_all)) / len(completed), 2),
        "chrf_pp_sent_mean": round(sum(chrf2.sentence_score(b, [a]).score for a, b in zip(r1_all, r2_all)) / len(completed), 2),
    }

    rows_500: Dict[str, Any] = {}
    rows_2016: Dict[str, Any] = {}

    def score_500(name: str, hyps: List[str], r1s: List[str], r2s: List[str]) -> Dict[str, Any]:
        return {
            "n": len(hyps),
            "ref1_chrf": round(chrf0.corpus_score(hyps, [r1s]).score, 2),
            "ref1_chrf_pp": round(chrf2.corpus_score(hyps, [r1s]).score, 2),
            "ref2_chrf": round(chrf0.corpus_score(hyps, [r2s]).score, 2),
            "ref2_chrf_pp": round(chrf2.corpus_score(hyps, [r2s]).score, 2),
            "dual_chrf": round(chrf0.corpus_score(hyps, [r1s, r2s]).score, 2),
            "dual_chrf_pp": round(chrf2.corpus_score(hyps, [r1s, r2s]).score, 2),
        }

    for name, fp in adapted_files:
        if not fp.exists():
            continue
        preds = {str(r["id"]): str(r.get("prediction", "")) for r in (json.loads(l) for l in open(fp, "r", encoding="utf-8") if l.strip())}
        matched = [r for r in completed if str(r["id"]) in preds]
        hyps = [preds[str(r["id"])] for r in matched]
        rows_500[name] = score_500(name, hyps, [r["ref1_dv"] for r in matched], [r["ref2_dv"] for r in matched])

    for name, fp in frontier_files:
        if not fp.exists():
            continue
        f_rows = json.load(open(fp, "r", encoding="utf-8"))
        by_en = {str(r.get("english", "")).strip(): str(r.get("prediction", "")) for r in f_rows if r.get("english")}
        matched = [r for r in completed if r["source_en"].strip() in by_en]
        hyps = [by_en[r["source_en"].strip()] for r in matched]
        rows_500[name] = score_500(name, hyps, [r["ref1_dv"] for r in matched], [r["ref2_dv"] for r in matched])

        # Full 2,016 scoring
        m_full = [r for r in full_tr_rows if r.get("translation", {}).get("en", "").strip() in by_en]
        if m_full:
            h_full = [by_en[r["translation"]["en"].strip()] for r in m_full]
            ref_full = [r["translation"]["dv"] for r in m_full]
            rows_2016[name] = {
                "n": len(m_full),
                "full_chrf": round(chrf0.corpus_score(h_full, [ref_full]).score, 2),
                "full_chrf_pp": round(chrf2.corpus_score(h_full, [ref_full]).score, 2),
            }

    return {
        "human_ref2_vs_ref1": human_entry,
        "dual_ref_500": rows_500,
        "full_2016_frontier": rows_2016,
    }


# =============================================================================
# Q2 (Part B): XLM-RoBERTa (COMET-22 / COMETKiwi) Thaana Validity Check
# =============================================================================
def run_q2b_xlmr_comet_check() -> Dict[str, Any]:
    from transformers import AutoTokenizer

    tr_rows = [json.loads(l) for l in open(DATA_HUMAN / "trans_dual_ref_500.jsonl", "r", encoding="utf-8") if l.strip()]
    ref2_texts = [r["ref2_dv"].strip() for r in tr_rows if r.get("ref2_dv", "").strip()]

    model_id = "xlm-roberta-large"
    tok = None
    err = None
    for cand in ("xlm-roberta-large", "xlm-roberta-base"):
        try:
            tok = AutoTokenizer.from_pretrained(cand)
            model_id = cand
            break
        except Exception as e:
            err = str(e)
    if tok is None:
        return {"status": "failed_to_load_tokenizer", "error": err}

    unk_id = tok.unk_token_id
    vocab = tok.get_vocab()
    thaana_vocab_tokens = [t for t in vocab.keys() if any(0x0780 <= ord(c) <= 0x07BF for c in t)]

    total_tokens = 0
    unk_tokens = 0
    total_words = 0
    sents_with_unk = 0
    sents_all_unk = 0

    for txt in ref2_texts:
        words = txt.split()
        total_words += len(words)
        ids = tok.encode(txt, add_special_tokens=False)
        n_tok = len(ids)
        n_unk = sum(1 for i in ids if i == unk_id)
        total_tokens += n_tok
        unk_tokens += n_unk
        if n_unk > 0:
            sents_with_unk += 1
        if n_tok > 0 and n_unk == n_tok:
            sents_all_unk += 1

    return {
        "status": "ok",
        "backbone": model_id,
        "vocab_size": len(vocab),
        "thaana_tokens_in_vocab": len(thaana_vocab_tokens),
        "n_sentences": len(ref2_texts),
        "total_words": total_words,
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "unk_token_rate_pct": round(100.0 * unk_tokens / max(total_tokens, 1), 2),
        "sentences_with_any_unk_pct": round(100.0 * sents_with_unk / max(len(ref2_texts), 1), 2),
        "sentences_100pct_unk_pct": round(100.0 * sents_all_unk / max(len(ref2_texts), 1), 2),
        "fertility_tok_per_word": round(total_tokens / max(total_words, 1), 3),
    }


# =============================================================================
# Q4: Thaana-GraphemeBPE PUA / Unicode Round-Trip Stress Test
# =============================================================================
def build_adversarial_suite() -> List[Tuple[str, str]]:
    """50 adversarial Dhivehi/Unicode edge cases."""
    cases: List[Tuple[str, str]] = [
        # 1-10: ZWJ (U+200D) and ZWNJ (U+200C) in Thaana words
        ("zwj_mid_word", "ދިވެހި\u200Dބަސް"),
        ("zwnj_mid_word", "ދިވެހި\u200Cރާއްޖެ"),
        ("zwj_between_akuru_fili", "މ\u200Dަޢުލޫމާތު"),
        ("zwnj_between_akuru_fili", "ރ\u200Cައްޔިތުން"),
        ("multi_zwj_zwnj", "ޤާނޫނު\u200Dއަސާސީ\u200Cގެ 100\u200Dވަނަ މާއްދާ"),
        ("leading_zwj", "\u200Dދިވެހި"),
        ("trailing_zwnj", "ދިވެހި\u200C"),
        ("zwj_zwnj_pair", "ރާއްޖެ\u200C\u200Dއަށް"),
        ("zwj_with_sukun", "ކަން\u200Dތައް"),
        ("zwnj_with_hus_noonu", "ކަނ\u200Cޑު"),
        # 11-20: Bare Hus Noonu (U+0782 without fili/sukun)
        ("hus_noonu_kandu", "ކަނޑު"),
        ("hus_noonu_handhu", "ހަނދު"),
        ("hus_noonu_bandhu", "ބަނދު"),
        ("hus_noonu_enme", "އެންމެ ކަނޑުގެ ހަނދު"),
        ("hus_noonu_contrast", "ކަނޑު އަދި ކަންތައް"),
        ("hus_noonu_double", "ހަނދުވަރު ކަނޑުމަތީގައި"),
        ("hus_noonu_initial", "ނޑު"),
        ("hus_noonu_final", "ކަނ"),
        ("hus_noonu_punct", "ކަނޑު، ހަނދު؛ ބަނދު؟"),
        ("hus_noonu_sukun_mix", "މަނަދޫ ކަނޑުބޯޓު"),
        # 21-30: Orphaned / double-fili OCR typos
        ("orphan_fili_start", "ަބަސް"),
        ("double_abafili", "މަަޢުލޫމާތު"),
        ("double_sukun", "ރަށްް"),
        ("triple_fili", "ދިިިވެހި"),
        ("mixed_fili_stack", "ކަިުެޮ"),
        ("fili_only_string", "ަާިީުޫެޭޮޯް"),
        ("fili_after_space", "ދިވެހި ަބަސް ިގައި"),
        ("sukun_at_start", "ްކަން"),
        ("fili_after_latin", "Dhivehiަ 123ި"),
        ("fili_after_punct", "،ަ ؟ި .ް"),
        # 31-40: Mixed Thaana + English + Arabic + ASCII & Arabic-Indic numerals
        ("thaana_english_mix", "Maldives (ދިވެހިރާއްޖެ) 2026 GDP: 4.5%"),
        ("thaana_arabic_mix", "بسم الله الرحمن الرحيم — ދިވެހިރާއްޖޭގެ ޤާނޫނުއަސާސީ"),
        ("arabic_indic_numerals", "މާއްދާ ١٢٣ އަދި ٤٥٦ (2026)"),
        ("thaana_tikhi_all", "ޙަޤީޤަތުގައި ޞައްޙަ ޢިލްމު ޛިކުރު ޠާހިރު ޡާލިމް ޣައިރު ޤާނޫނު ޥާޢިޡް"),
        ("dialectal_naa", "ޱަވިޔަނި ޱިޱު"),
        ("url_in_thaana", "މައުލޫމާތު: https://saruna.mnu.edu.mv/handle/123456789/100"),
        ("email_in_thaana", "އީމެއިލް: info@presidency.gov.mv އަށް ފޮނުއްވާ."),
        ("brackets_quotes", "«ދިވެހި» \"ރާއްޖެ\" [2026] {Test} (α=0.05)"),
        ("math_symbols", "50% + 25% = 75% (±2.2%) — ދިވެހި"),
        ("newlines_tabs", "ފުރަތަމަ ސަފުޙާ\nދެވަނަ ސަފުޙާ\tތިންވަނަ"),
        # 41-50: Edge Unicode, punctuation, long agglutinative chains, empty-adjacent
        ("long_agglutinative", "ދިވެހިރާއްޖޭގެރައްޔިތުންގެމަޖިލީހުގެމެންބަރުންނަށްޓަކައި"),
        ("thaana_punct_all", "ދިވެހި، ޢަރަބި؛ ސުވާލު؟ ޖަވާބު! — «ނިމުނީ»."),
        ("all_10_fili_on_alifu", "އަ އާ އި އީ އު އޫ އެ އޭ އޮ އޯ އް"),
        ("all_24_akuru_bare", "ހށނރބޅކއވމފދތލގޏސޑޒޓޔޕޖޗ"),
        ("emoji_and_thaana", "ދިވެހިރާއްޖެ 🇲🇻 2026!"),
        ("nfd_like_latin_mix", "Mal\u0065\u0301 Latin — މާލެ"),
        ("nbsp_in_thaana", "ދިވެހި\u00A0ރާއްޖެ"),
        ("rtl_marks", "\u200Fދިވެހިރާއްޖެ\u200E"),
        ("single_char_thaana", "ހ"),
        ("punctuation_only", "؟،؛.!—–()[]{}"),
    ]
    assert len(cases) == 50
    return cases


def run_q4_roundtrip_audit() -> Dict[str, Any]:
    encode_pua, decode_pua = build_pua_codec()
    tok = Tokenizer.from_file(str(ROOT / "results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json"))

    def roundtrip(x: str) -> Tuple[str, str, bool]:
        nfc = unicodedata.normalize("NFC", x)
        pua_in = encode_pua(nfc)
        ids = tok.encode(pua_in, add_special_tokens=False).ids
        decoded = decode_pua(tok.decode(ids, skip_special_tokens=True))
        return nfc, decoded, (decoded == nfc)

    def eval_suite(items: List[Tuple[str, str]]) -> Dict[str, Any]:
        total = len(items)
        exact_pass = 0
        ws_norm_pass = 0
        failures: List[Dict[str, Any]] = []
        for label, txt in items:
            nfc, dec, ok = roundtrip(txt)
            if ok:
                exact_pass += 1
                ws_norm_pass += 1
            else:
                if " ".join(dec.split()) == " ".join(nfc.split()):
                    ws_norm_pass += 1
                if len(failures) < 15:
                    # Find first differing index
                    diff_idx = next((i for i, (a, b) in enumerate(zip(nfc, dec)) if a != b), min(len(nfc), len(dec)))
                    failures.append({
                        "label": label,
                        "len_in": len(nfc),
                        "len_out": len(dec),
                        "diff_idx": diff_idx,
                        "in_snippet_repr": repr(nfc[max(0, diff_idx - 10) : diff_idx + 20]),
                        "out_snippet_repr": repr(dec[max(0, diff_idx - 10) : diff_idx + 20]),
                    })
        return {
            "total": total,
            "bit_exact_pass": exact_pass,
            "bit_exact_rate_pct": round(100.0 * exact_pass / max(total, 1), 4),
            "ws_normalized_pass": ws_norm_pass,
            "ws_normalized_rate_pct": round(100.0 * ws_norm_pass / max(total, 1), 4),
            "n_failures": total - exact_pass,
            "sample_failures": failures,
        }

    # (a) All 5,220 benchmark items
    bench_items: List[Tuple[str, str]] = []
    with open(ROOT / "data/v1_repo/mcq/data/mcq_dataset_v2.jsonl", "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            opts = r.get("options") or r.get("choices") or []
            s = " ".join([str(r.get("question", ""))] + [str(o) for o in opts]).strip()
            bench_items.append((f"mcq_{idx}", s))
    with open(ROOT / "data/v1_repo/context_qa/data/dhivehi_squad.jsonl", "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            ans = r.get("answer", "")
            if isinstance(ans, dict):
                ans = (ans.get("text") or [""])[0]
            s = f"{r.get('context', '')} {r.get('question', '')} {ans}".strip()
            bench_items.append((f"qa_{idx}", s))
    with open(ROOT / "data/v1_repo/translation/translation.jsonl", "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            s = str(r.get("translation", {}).get("dv", "")).strip()
            bench_items.append((f"trans_{idx}", s))

    # (b) All 85,417 clean corpus documents
    corpus_items: List[Tuple[str, str]] = []
    with open(ROOT / "data/processed/dhivehi_clean_pretrain.jsonl", "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            txt = json.loads(line).get("text", "")
            corpus_items.append((f"doc_{idx}", txt))

    # (c) 50-string adversarial suite
    adv_items = build_adversarial_suite()

    return {
        "benchmark_5220": eval_suite(bench_items),
        "clean_corpus_85417": eval_suite(corpus_items),
        "adversarial_50": eval_suite(adv_items),
    }


# =============================================================================
# Q7: Expanded CPU Intrinsic Tokenizer Ablation (+8,192 on Exact 8,106 Segments)
# =============================================================================
def load_heldout_8106() -> List[str]:
    """Exact loader copied from scripts/10_test_sentencepiece_unigram.py (8,106 segments)."""
    texts: List[str] = []
    with open(ROOT / "data/v1_repo/translation/translation.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            dv = json.loads(line).get("translation", {}).get("dv", "").strip()
            if dv:
                texts.append(unicodedata.normalize("NFC", dv))
    with open(ROOT / "data/v1_repo/context_qa/data/dhivehi_squad.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            for k in ("context", "question"):
                v = str(r.get(k) or "").strip()
                if v:
                    texts.append(unicodedata.normalize("NFC", v))
            ans = r.get("answer", "")
            if isinstance(ans, dict):
                ans = (ans.get("text") or [""])[0]
            if str(ans).strip():
                texts.append(unicodedata.normalize("NFC", str(ans).strip()))
    with open(ROOT / "data/v1_repo/mcq/data/mcq_dataset_v2.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            q = str(r.get("question") or "").strip()
            opts = [str(o).strip() for o in (r.get("options") or r.get("choices") or []) if str(o).strip()]
            comb = " ".join([q] + opts).strip()
            if comb:
                texts.append(unicodedata.normalize("NFC", comb))
    return texts


def eval_intrinsic_pieces(texts: List[str], encode_pieces_fn: Callable[[str], List[str]]) -> Dict[str, float]:
    total_words = 0
    total_chars = 0
    total_tokens = 0
    orphaned_fili_tokens = 0
    total_fili_chars = 0
    detached_fili_chars = 0
    byte_or_unk_tokens = 0

    for txt in texts:
        total_words += len(txt.split())
        total_chars += len(txt)
        for ch in txt:
            if ch in FILI_SET:
                total_fili_chars += 1
        pieces = encode_pieces_fn(txt)
        total_tokens += len(pieces)
        for p in pieces:
            if BYTE_TOK_RE.match(p) or p in ("[UNK]", "<unk>"):
                byte_or_unk_tokens += 1
                continue
            p_clean = p.lstrip("▁Ġ# ")
            if p_clean and p_clean[0] in FILI_SET:
                orphaned_fili_tokens += 1
                detached_fili_chars += 1

    return {
        "total_tokens": total_tokens,
        "fertility_tok_per_word": round(total_tokens / max(total_words, 1), 3),
        "compression_char_per_tok": round(total_chars / max(total_tokens, 1), 3),
        "orphaned_fili_tok_pct": round(100.0 * orphaned_fili_tokens / max(total_tokens, 1), 3),
        "detached_fili_char_pct": round(100.0 * detached_fili_chars / max(total_fili_chars, 1), 3),
        "byte_fallback_or_unk_pct": round(100.0 * byte_or_unk_tokens / max(total_tokens, 1), 3),
    }


def run_q7_intrinsic_ablation() -> Dict[str, Any]:
    encode_pua, decode_pua = build_pua_codec()
    existing = json.load(open(ROOT / "results/wp3_sentencepiece_comparison.json", "r", encoding="utf-8"))
    heldout = load_heldout_8106()

    raw_texts: List[str] = []
    pua_texts: List[str] = []
    with open(ROOT / "data/processed/dhivehi_clean_pretrain.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            txt = unicodedata.normalize("NFC", json.loads(line).get("text", "").strip())
            if txt:
                raw_texts.append(txt)
                pua_texts.append(encode_pua(txt))

    # (a1) Mark-Aware Regex BPE (Word-Level: groups Unicode letters+marks \p{L}\p{M}* per word, no PUA)
    tok_regex_word = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    tok_regex_word.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"\s?(?:\p{L}\p{M}*)+|\s?[^\s\p{L}\p{M}]+"), behavior="isolated"),
        pre_tokenizers.Metaspace(),
    ])
    tok_regex_word.decoder = decoders.Metaspace()
    tok_regex_word.train_from_iterator(
        raw_texts,
        trainer=trainers.BpeTrainer(vocab_size=8192, min_frequency=2, special_tokens=["<unk>", "<s>", "</s>", "<pad>"]),
    )

    # (a2) Mark-Aware Regex BPE (Cluster-Isolated: isolates each \p{L}\p{M}* cluster so BPE cannot split fili, no PUA)
    tok_regex_cluster = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    tok_regex_cluster.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"\s?\p{L}\p{M}*|\s?[^\s\p{L}\p{M}]+"), behavior="isolated"),
        pre_tokenizers.Metaspace(),
    ])
    tok_regex_cluster.decoder = decoders.Metaspace()
    tok_regex_cluster.train_from_iterator(
        raw_texts,
        trainer=trainers.BpeTrainer(vocab_size=8192, min_frequency=2, special_tokens=["<unk>", "<s>", "</s>", "<pad>"]),
    )

    # (b) Grapheme-Aware WordPiece (PUA ligature binding + WordPiece at +8,192)
    tok_wp = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok_wp.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_wp.decoder = decoders.WordPiece(prefix="##")
    tok_wp.train_from_iterator(
        pua_texts,
        trainer=trainers.WordPieceTrainer(
            vocab_size=8192,
            min_frequency=2,
            special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]"],
            continuing_subword_prefix="##",
        ),
    )

    res_regex_word = eval_intrinsic_pieces(heldout, lambda t: tok_regex_word.encode(t).tokens)
    res_regex_cluster = eval_intrinsic_pieces(heldout, lambda t: tok_regex_cluster.encode(t).tokens)
    res_wp = eval_intrinsic_pieces(heldout, lambda t: [decode_pua(p) for p in tok_wp.encode(encode_pua(t)).tokens])

    combined = {}
    for k, v in existing["tokenizers"].items():
        combined[k] = {
            "total_tokens": v["total_tokens"],
            "fertility_tok_per_word": v["fertility_tok_per_word"],
            "compression_char_per_tok": v["compression_char_per_tok"],
            "orphaned_fili_tok_pct": v["orphaned_fili_tok_pct"],
            "detached_fili_char_pct": v["detached_fili_char_pct"],
            "byte_fallback_or_unk_pct": v["byte_fallback_pct"],
        }
    combined["Mark-Aware Regex BPE (Word \\p{L}\\p{M}*, +8k)"] = res_regex_word
    combined["Mark-Aware Regex BPE (Cluster \\p{L}\\p{M}*, +8k)"] = res_regex_cluster
    combined["Grapheme-Aware WordPiece (PUA, +8k)"] = res_wp

    return {
        "corpus_docs": len(raw_texts),
        "heldout_segments": len(heldout),
        "tokenizers": combined,
    }


# =============================================================================
# Q5: Public infini-gram N-Gram Exposure Check
# =============================================================================
def run_q5_infinigram_audit() -> Dict[str, Any]:
    rng = random.Random(42)
    tr_rows = [json.loads(l) for l in open(ROOT / "data/v1_repo/translation/translation.jsonl", "r", encoding="utf-8") if l.strip()]

    const_pool = [r["translation"]["dv"].strip() for r in tr_rows if r.get("source") == "maldives_constitution" and len(r["translation"]["dv"].split()) >= 6]
    news_pool = [r["translation"]["dv"].strip() for r in tr_rows if r.get("source") in ("presidency", "presidential-address") and len(r["translation"]["dv"].split()) >= 6]

    saruna_pool: List[str] = []
    with open(ROOT / "data/processed/dhivehi_clean_pretrain.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            src = str(r.get("source", ""))
            if src in ("viyavi_ultra", "mnu_saruna_txt", "archival_ocr", "refined_manifest") or src.startswith("saruna_ocr_unused"):
                txt = r.get("text", "").strip()
                if len(txt.split()) >= 10:
                    saruna_pool.append(txt)

    rng.shuffle(const_pool)
    rng.shuffle(news_pool)
    rng.shuffle(saruna_pool)

    strata = {
        "constitution_50": const_pool[:50],
        "presidency_news_50": news_pool[:50],
        "offline_saruna_50": saruna_pool[:50],
    }

    endpoint = "https://api.infini-gram.io/"
    # Probe reachable index cleanly first
    candidate_indices = ["v4_dolma-v1_7_llama", "v4_rpj_llama_s4", "v4_pileval_llama"]
    active_index: Optional[str] = None
    probe_error: Optional[str] = None
    session = requests.Session()
    for idx_name in candidate_indices:
        try:
            resp = session.post(
                endpoint,
                json={"index": idx_name, "query_type": "count", "query": "the Constitution of the Maldives"},
                timeout=8,
            )
            if resp.status_code == 200 and "count" in resp.json():
                active_index = idx_name
                break
            probe_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as e:
            probe_error = str(e)

    if active_index is None:
        return {
            "status": "unreachable_or_error",
            "endpoint": endpoint,
            "tried_indices": candidate_indices,
            "error": probe_error,
        }

    strata_summary: Dict[str, Any] = {}
    errors_total = 0
    for sname, texts in strata.items():
        hits_gt0 = 0
        counts: List[int] = []
        n_ok = 0
        for txt in texts:
            words = txt.split()
            # Use a 6-word (~13+ UTF-8/BPE token) substring window for high specificity
            q = " ".join(words[: min(6, len(words))])
            try:
                resp = session.post(
                    endpoint,
                    json={"index": active_index, "query_type": "count", "query": q},
                    timeout=8,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if "count" in data:
                        c = int(data["count"])
                        counts.append(c)
                        n_ok += 1
                        if c > 0:
                            hits_gt0 += 1
                    else:
                        errors_total += 1
                else:
                    errors_total += 1
            except Exception:
                errors_total += 1
            time.sleep(0.12)
        strata_summary[sname] = {
            "n_queried": len(texts),
            "n_ok": n_ok,
            "n_hits_gt0": hits_gt0,
            "hit_rate_pct": round(100.0 * hits_gt0 / max(n_ok, 1), 2),
            "max_count": max(counts) if counts else 0,
            "mean_count": round(sum(counts) / max(n_ok, 1), 2),
        }

    return {
        "status": "ok",
        "endpoint": endpoint,
        "index": active_index,
        "query_window_words": 6,
        "errors_total": errors_total,
        "strata": strata_summary,
    }


# =============================================================================
# Main Runner & Pretty Summary Printer
# =============================================================================
def main() -> None:
    t0 = time.time()
    print("Running Q1: Dhivehi-NormF1 Suffix Sensitivity & False-Positive Audit...")
    q1 = run_q1_normf1_audit()

    print("Running Q2 (Part A): Uniform chrF (word_order=0) & chrF++ (word_order=2) Harmonization...")
    q2a = run_q2a_chrf_harmonization()

    print("Running Q2 (Part B): XLM-RoBERTa / COMET Thaana Validity Check...")
    q2b = run_q2b_xlmr_comet_check()

    print("Running Q4: Thaana-GraphemeBPE PUA / Unicode Round-Trip Stress Test...")
    q4 = run_q4_roundtrip_audit()

    print("Running Q7: Expanded CPU Intrinsic Tokenizer Ablation (8,106 Held-Out Segments, +8,192 Vocab)...")
    q7 = run_q7_intrinsic_ablation()

    print("Running Q5: Public infini-gram N-Gram Exposure Check...")
    q5 = run_q5_infinigram_audit()

    results = {
        "elapsed_sec": round(time.time() - t0, 1),
        "Q1_normf1_sensitivity": q1,
        "Q2A_chrf_harmonization": q2a,
        "Q2B_xlmr_comet_validity": q2b,
        "Q4_pua_roundtrip_stress": q4,
        "Q7_intrinsic_tokenizer_ablation": q7,
        "Q5_infinigram_exposure": q5,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- PRINT CLEAN SUMMARY TABLES ----
    print("\n" + "=" * 100)
    print("Q1: Dhivehi-NormF1 SUFFIX SENSITIVITY (N=500 Human; 13 Models Dual-Ref)")
    print("=" * 100)
    ab_keys = ["exact_surface_0sfx", "full_normf1_7sfx", "leave_out_eve", "leave_out_thah", "leave_out_case_sfx"]
    print(f"{'Model / Ceiling':<32} | {'Exact(0)':>8} | {'Full(7)':>8} | {'-eve':>8} | {'-thah':>8} | {'-case':>8}")
    print("-" * 86)
    print(
        f"{'Human (Ref 2 vs Ref 1)':<32} | "
        + " | ".join(f"{q1['ablations'][k]['human_ref2_vs_ref1']:>8.2f}" for k in ab_keys)
    )
    print("-" * 86)
    for m in q1["model_order"]:
        print(
            f"{m:<32} | "
            + " | ".join(f"{q1['ablations'][k]['models_dual_ref'][m]:>8.2f}" for k in ab_keys)
        )
    print("-" * 86)
    print(
        f"{'Spearman rho vs Full (13 mods)':<32} | "
        + " | ".join(f"{q1['ablations'][k]['spearman_rho_vs_full_normf1']:>8.4f}" for k in ab_keys)
    )
    fp = q1["false_positive_negative_control_shift1"]
    print(
        f"False-Positive Shift (+1, N={fp['n_pairs']}): Exact F1 = {fp['exact_surface_f1_mean']:.3f}% "
        f"(nonzero {fp['nonzero_pct_exact']}%) vs. Dhivehi-NormF1 = {fp['dhivehi_norm_f1_mean']:.3f}% "
        f"(nonzero {fp['nonzero_pct_norm']}%, delta = {fp['delta_norm_minus_exact']:+.3f})"
    )

    print("\n" + "=" * 100)
    print("Q2 (Part A): UNIFORM chrF (word_order=0) vs. chrF++ (word_order=2) ON EN->DV DUAL-REF 500")
    print("=" * 100)
    h = q2a["human_ref2_vs_ref1"]
    print(f"Human Ref 2 vs Ref 1 (N=500): Corpus chrF={h['chrf_corpus']:.2f} | chrF++={h['chrf_pp_corpus']:.2f} | Sent chrF={h['chrf_sent_mean']:.2f} | chrF++={h['chrf_pp_sent_mean']:.2f}")
    print(f"{'Model':<30} | {'R1 chrF':>7} | {'R1 ++':>7} | {'R2 chrF':>7} | {'R2 ++':>7} | {'Dual chrF':>9} | {'Dual ++':>7} | {'2016 chrF / ++':>15}")
    print("-" * 106)
    for m, d in q2a["dual_ref_500"].items():
        f2016 = q2a["full_2016_frontier"].get(m)
        f_str = f"{f2016['full_chrf']:.2f} / {f2016['full_chrf_pp']:.2f}" if f2016 else "---"
        print(
            f"{m:<30} | {d['ref1_chrf']:>7.2f} | {d['ref1_chrf_pp']:>7.2f} | "
            f"{d['ref2_chrf']:>7.2f} | {d['ref2_chrf_pp']:>7.2f} | "
            f"{d['dual_chrf']:>9.2f} | {d['dual_chrf_pp']:>7.2f} | {f_str:>15}"
        )

    print("\n" + "=" * 100)
    print("Q2 (Part B): XLM-RoBERTa (COMET-22 / COMETKiwi) THAANA VALIDITY CHECK (N=500 Ref 2)")
    print("=" * 100)
    print(json.dumps(q2b, indent=2))

    print("\n" + "=" * 100)
    print("Q4: Thaana-GraphemeBPE PUA / UNICODE ROUND-TRIP STRESS TEST")
    print("=" * 100)
    for suite_name, s in q4.items():
        print(
            f"{suite_name:<22}: {s['bit_exact_pass']}/{s['total']} bit-exact ({s['bit_exact_rate_pct']}%) | "
            f"ws-norm {s['ws_normalized_pass']}/{s['total']} ({s['ws_normalized_rate_pct']}%) | failures={s['n_failures']}"
        )
        for fail in s["sample_failures"][:5]:
            print(f"   FAIL [{fail['label']}] @idx={fail['diff_idx']}: in={fail['in_snippet_repr']} -> out={fail['out_snippet_repr']}")

    print("\n" + "=" * 100)
    print(f"Q7: EXPANDED CPU INTRINSIC TOKENIZER ABLATION (N={q7['heldout_segments']} Held-Out Segments, +8,192 Vocab)")
    print("=" * 100)
    print(f"{'Tokenizer Variant':<46} | {'Total Toks':>10} | {'Fertility':>9} | {'Char/Tok':>8} | {'OrphFili%':>9} | {'FB/UNK%':>8}")
    print("-" * 105)
    for tname, m in q7["tokenizers"].items():
        print(
            f"{tname:<46} | {m['total_tokens']:>10,} | {m['fertility_tok_per_word']:>8.3f}x | "
            f"{m['compression_char_per_tok']:>8.3f} | {m['orphaned_fili_tok_pct']:>8.3f}% | {m['byte_fallback_or_unk_pct']:>7.3f}%"
        )

    print("\n" + "=" * 100)
    print("Q5: PUBLIC INFINI-GRAM N-GRAM EXPOSURE AUDIT")
    print("=" * 100)
    print(json.dumps(q5, indent=2))
    print(f"\nSaved complete JSON report to {OUT_PATH} in {results['elapsed_sec']}s.")


if __name__ == "__main__":
    main()

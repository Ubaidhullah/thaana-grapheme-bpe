#!/usr/bin/env python3
"""
Round-2 Zero-GPU CPU Audits addressing RM-04, RM-05, RM-08, RM-09, RM-10:
  1. RM-05: Verify Gemma-2 SentencePiece model_type (BPE vs Unigram) from cached tokenizer.json.
  2. RM-04: Dhivehi-NormF1 component ablation (exact vs suffix-only vs window-only vs -akee vs full)
            + full-context verbosity-gaming check on N=500 QA.
  3. RM-08: 256-token target truncation rate under Qwen2.5 M0 / Gemma-2 M0 / Thaana-GraphemeBPE (+8k)
            + short-target (<=10 words) M0-SFT collapse check.
  4. RM-09: Corpus-level & sentence-level paired bootstrap (B=10,000) for M5-SFT vs Gemma-4-31B-It,
            Qwen2.5-3B M5-SFT (Proto A) per-domain Table 27 row, and full-track domain-reweighted average.
  5. RM-10: Item-level (N=200, 98 Gemma, 102 Qwen) & QA/MT disaggregated blind A/B stats + Wilson CIs.

Saves all verified outputs to `results/round2_zero_gpu_audits.json`.
"""
from __future__ import annotations

import collections
import importlib.util
import json
import math
import pathlib
import random
import re
import sys
import unicodedata
from typing import Any, Dict, List

import numpy as np
import sacrebleu
from tokenizers import Tokenizer
from transformers import AutoTokenizer

ROOT = pathlib.Path("/Users/ubaidhullahhameed/projects/dhivehi-bench-v2")
sys.path.insert(0, str(ROOT / "scripts"))

spec13 = importlib.util.spec_from_file_location("s13", str(ROOT / "scripts/13_score_expanded_human_eval.py"))
s13 = importlib.util.module_from_spec(spec13)
spec13.loader.exec_module(s13)

OUT_JSON = ROOT / "results" / "round2_zero_gpu_audits.json"


def check_rm05_gemma_model_type() -> Dict[str, Any]:
    print("\n=== RM-05: GEMMA-2 TOKENIZER MODEL_TYPE CHECK ===")
    cache = pathlib.Path.home() / ".cache/huggingface/hub/models--unsloth--gemma-2-2b-it"
    tjson = next(cache.rglob("tokenizer.json"))
    d = json.loads(tjson.read_text(encoding="utf-8"))
    mtype = d.get("model", {}).get("type")
    print(f"Gemma-2-2B-It tokenizer.json model.type = {mtype} (vocab={len(d.get('model', {}).get('vocab', {}))})")
    return {"model_type": mtype, "vocab_size": len(d.get("model", {}).get("vocab", {}))}


def check_rm04_normf1_ablation() -> Dict[str, Any]:
    print("\n=== RM-04: DHIVEHI-NORMF1 COMPONENT ABLATION & VERBOSITY CHECK ===")
    qa_rows = [json.loads(l) for l in (ROOT / "data/human_eval_v2/qa_dual_ref_500.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # Check exact compute_dhivehi_norm_f1 in wp3 (scripts/06_train_stage1_stage2.py)
    wp3 = s13.wp3

    def strip_punct_only(text: str) -> List[str]:
        t = unicodedata.normalize("NFC", text or "").strip()
        t = re.sub(r"[.,!?;:\"'“”‘’()\[\]؟،۔\-]+", " ", t)
        return [w for w in t.split() if w]

    def f1_pair(a: List[str], b: List[str]) -> float:
        return wp3.compute_f1_pair(a, b)

    def window_f1(pred_toks: List[str], gold_toks: List[str]) -> float:
        if not pred_toks or not gold_toks:
            return 0.0
        best = f1_pair(pred_toks, gold_toks)
        g_len = len(gold_toks)
        if len(pred_toks) > g_len:
            for wlen in range(max(1, g_len - 1), min(len(pred_toks), g_len + 3) + 1):
                for i in range(0, len(pred_toks) - wlen + 1):
                    sc = f1_pair(pred_toks[i : i + wlen], gold_toks)
                    if sc > best:
                        best = sc
        return best

    def norm_no_akee(text: str) -> List[str]:
        toks = wp3.normalize_dhivehi_morphemes(text)
        # Re-run without stripping -akee by checking raw tokens
        t = unicodedata.normalize("NFC", text or "").strip()
        t = re.sub(r"[\u200B-\u200F\uFEFF]", "", t)
        t = re.sub(r"[.,!?;:\"'“”‘’()\[\]؟،۔\-]+", " ", t)
        sfx_no_akee = ("އެވެ", "ގައި", "އަށް", "ގެ", "ތައް", "ން")
        out = []
        for w in t.split():
            if not w or re.fullmatch(r"[A-Za-z0-9]+", w):
                continue
            changed = True
            while changed:
                changed = False
                for s in sfx_no_akee:
                    if w.endswith(s) and len(w) > len(s) + 1:
                        w = w[: -len(s)]
                        changed = True
                        break
            out.append(w)
        return out

    exact_scores, sfx_only_scores, win_only_scores, no_akee_scores, full_scores, ctx_gaming_scores = [], [], [], [], [], []
    for r in qa_rows:
        r1 = r.get("ref1_answer") or r.get("ref1") or ""
        r2 = r.get("ref2_answer") or r.get("ref2") or ""
        ctx = r.get("context") or ""
        p1, p2 = strip_punct_only(r1), strip_punct_only(r2)
        n1, n2 = wp3.normalize_dhivehi_morphemes(r1), wp3.normalize_dhivehi_morphemes(r2)
        exact_scores.append(f1_pair(p2, p1))
        sfx_only_scores.append(f1_pair(n2, n1))
        win_only_scores.append(window_f1(p2, p1))
        no_akee_scores.append(window_f1(norm_no_akee(r2), norm_no_akee(r1)))
        full_scores.append(wp3.dhivehi_norm_f1(r2, r1) if hasattr(wp3, "dhivehi_norm_f1") else window_f1(n2, n1))
        if ctx:
            ctx_gaming_scores.append(wp3.dhivehi_norm_f1(ctx, r1) if hasattr(wp3, "dhivehi_norm_f1") else window_f1(wp3.normalize_dhivehi_morphemes(ctx), n1))

    res = {
        "n": len(qa_rows),
        "human_exact_f1": round(float(np.mean(exact_scores)), 2),
        "human_suffix_only_no_window": round(float(np.mean(sfx_only_scores)), 2),
        "human_window_only_no_suffix": round(float(np.mean(win_only_scores)), 2),
        "human_leave_out_akee": round(float(np.mean(no_akee_scores)), 2),
        "human_full_normf1": round(float(np.mean(full_scores)), 2),
        "full_context_verbosity_gaming": round(float(np.mean(ctx_gaming_scores)), 2) if ctx_gaming_scores else None,
        "has_dhivehi_norm_f1_fn": hasattr(wp3, "dhivehi_norm_f1"),
    }
    print("RM-04 results:", res)
    return res


def check_rm08_truncation_and_short_targets() -> Dict[str, Any]:
    print("\n=== RM-08: 256-TOKEN TRUNCATION & SHORT-TARGET M0-SFT COLLAPSE ===")
    tok_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", local_files_only=True)
    tok_gemma = AutoTokenizer.from_pretrained("unsloth/gemma-2-2b-it", local_files_only=True)

    # Load M0-SFT and M5-SFT predictions on N=500 MT
    q_m0 = [json.loads(l) for l in (ROOT / "results/predictions/sft_qwen3b_M0_SFT_protoA_trans.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    g_m0 = [json.loads(l) for l in (ROOT / "results/predictions/sft_gemma2b_M0_SFT_protoA_trans.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dual_rows = [json.loads(l) for l in (ROOT / "data/human_eval_v2/trans_dual_ref_500.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Check % of targets > 256 tokens under Qwen M0 and Gemma M0
    q_lens = [len(tok_qwen.encode(r["target"], add_special_tokens=False)) for r in q_m0]
    g_lens = [len(tok_gemma.encode(r["target"], add_special_tokens=False)) for r in g_m0]
    q_over_256 = sum(1 for l in q_lens if l > 256)
    g_over_256 = sum(1 for l in g_lens if l > 256)

    # Check Qwen2.5-3B M0-SFT strictly on short targets (<= 10 Dhivehi words, never truncated!)
    short_idx = [i for i, r in enumerate(q_m0) if len(r["target"].split()) <= 10]
    short_preds = [q_m0[i]["prediction"] for i in short_idx]
    short_refs = [q_m0[i]["target"] for i in short_idx]
    short_loops = sum(1 for i in short_idx if q_m0[i].get("loop", False))
    short_fffd = sum(1 for p in short_preds if "\ufffd" in p)
    chrf2 = sacrebleu.metrics.CHRF(word_order=2)
    short_chrf = round(chrf2.corpus_score(short_preds, [short_refs]).score, 2) if short_idx else 0.0

    # Also check Qwen2.5-3B M0-SFT on targets with <= 128 tokens (well under 256 cap)
    tok128_idx = [i for i, l in enumerate(q_lens) if l <= 128]
    tok128_fffd = sum(1 for i in tok128_idx if "\ufffd" in q_m0[i]["prediction"])
    tok128_loops = sum(1 for i in tok128_idx if q_m0[i].get("loop", False))

    res = {
        "n_mt_500": len(q_m0),
        "qwen_m0_targets_over_256_n": q_over_256,
        "qwen_m0_targets_over_256_pct": round(100.0 * q_over_256 / len(q_m0), 1),
        "gemma_m0_targets_over_256_n": g_over_256,
        "gemma_m0_targets_over_256_pct": round(100.0 * g_over_256 / len(g_m0), 1),
        "short_le10w_n": len(short_idx),
        "short_le10w_max_qwen_toks": max(q_lens[i] for i in short_idx) if short_idx else 0,
        "short_le10w_loop_pct": round(100.0 * short_loops / len(short_idx), 1) if short_idx else 0.0,
        "short_le10w_fffd_pct": round(100.0 * short_fffd / len(short_idx), 1) if short_idx else 0.0,
        "short_le10w_chrf_pp": short_chrf,
        "tok_le128_n": len(tok128_idx),
        "tok_le128_loop_pct": round(100.0 * tok128_loops / len(tok128_idx), 1) if tok128_idx else 0.0,
        "tok_le128_fffd_pct": round(100.0 * tok128_fffd / len(tok128_idx), 1) if tok128_idx else 0.0,
    }
    print("RM-08 results:", res)
    return res


def check_rm09_bootstrap_and_domain() -> Dict[str, Any]:
    print("\n=== RM-09: CORPUS BOOTSTRAP (B=10,000), QWEN PROTO-A DOMAIN, & REWEIGHTED MACRO ===")
    trans_meta = [json.loads(l) for l in (ROOT / "data/v1_repo/translation/translation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dual_rows = [json.loads(l) for l in (ROOT / "data/human_eval_v2/trans_dual_ref_500.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    def map_dom(d):
        d = (d or "").lower()
        return "Constitution" if d == "legal" else ("Presidency News" if d == "news" else "Prose & Speeches")

    en_to_dom = {r["translation"]["en"].strip(): map_dom(r.get("domain", "")) for r in trans_meta}
    en_to_idx = {r["translation"]["en"].strip(): i for i, r in enumerate(trans_meta)}

    dual_doms, dual_v1_idx = [], []
    for r in dual_rows:
        en = r["source_en"].strip()
        dom = en_to_dom.get(en)
        idx = en_to_idx.get(en, -1)
        if dom is None:
            for k, v in en_to_dom.items():
                if en[:40] in k or k[:40] in en:
                    dom, idx = v, en_to_idx[k]
                    break
        dual_doms.append(dom)
        dual_v1_idx.append(idx)

    def load_sft(fname):
        rows = [json.loads(l) for l in (ROOT / "results/predictions" / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        m = {r["en"].strip(): r["prediction"] for r in rows if "en" in r}
        return [m.get(r["source_en"].strip(), rows[i]["prediction"]) for i, r in enumerate(dual_rows)]

    def load_v1(fname):
        rows = json.loads((ROOT / "data/v1_repo/results" / fname).read_text(encoding="utf-8"))
        return [rows[idx]["prediction"] for idx in dual_v1_idx]

    preds = {
        "Gemma-2-2B M5-SFT (Proto B)": load_sft("sft_gemma2b_M5_SFT_protoB_trans.jsonl"),
        "Gemma-2-2B M5-SFT (Proto A)": load_sft("sft_gemma2b_M5_SFT_protoA_trans.jsonl"),
        "Qwen2.5-3B M5-SFT (Proto B)": load_sft("sft_qwen3b_M5_SFT_protoB_trans.jsonl"),
        "Qwen2.5-3B M5-SFT (Proto A)": load_sft("sft_qwen3b_M5_SFT_protoA_trans.jsonl"),
        "Gemma-2-2B M0-SFT (Proto A)": load_sft("sft_gemma2b_M0_SFT_protoA_trans.jsonl"),
        "Gemma-4-31B-It": load_v1("translation_gemma4_full.json"),
        "Llama-3.1-70B-Instruct": load_v1("translation_llama70b.json"),
        "Gemma-2-27B-It": load_v1("translation_gemma27b.json"),
        "Qwen-2.5-72B-Instruct": load_v1("translation_qwen72b.json"),
    }

    ref1s = [r["ref1_dv"] for r in dual_rows]
    ref2s = [r["ref2_dv"] for r in dual_rows]
    chrf2 = sacrebleu.metrics.CHRF(word_order=2)

    # Full 2,016 MT track domain weights: Const 229/2016, News 1003/2016, Prose 784/2016
    weights = {"Constitution": 229 / 2016, "Presidency News": 1003 / 2016, "Prose & Speeches": 784 / 2016}
    dom_table = {}
    print("Domain-split & Full-Track Reweighted Ref2 chrF++:")
    for name, p in preds.items():
        row = {}
        for dom in ["Constitution", "Presidency News", "Prose & Speeches"]:
            idxs = [i for i, d in enumerate(dual_doms) if d == dom]
            r2 = round(chrf2.corpus_score([p[i] for i in idxs], [[ref2s[i] for i in idxs]]).score, 2)
            du = round(chrf2.corpus_score([p[i] for i in idxs], [[ref1s[i] for i in idxs], [ref2s[i] for i in idxs]]).score, 2)
            row[dom] = {"ref2": r2, "dual": du}
        rew_r2 = round(sum(weights[d] * row[d]["ref2"] for d in weights), 2)
        rew_du = round(sum(weights[d] * row[d]["dual"] for d in weights), 2)
        row["reweighted_ref2"] = rew_r2
        row["reweighted_dual"] = rew_du
        dom_table[name] = row
        print(f"  {name:30s} | Const={row['Constitution']['ref2']:5.2f}/{row['Constitution']['dual']:5.2f} | News={row['Presidency News']['ref2']:5.2f}/{row['Presidency News']['dual']:5.2f} | Prose={row['Prose & Speeches']['ref2']:5.2f}/{row['Prose & Speeches']['dual']:5.2f} | Reweighted={rew_r2:5.2f}/{rew_du:5.2f}")

    # Fast exact corpus-level paired bootstrap (B=2,000 for speed, using sufficient n-gram stats!)
    # SacreBLEU CHRF(word_order=2) corpus score is computed from per-sentence sufficient stats!
    def precompute_stats(hyps, refs):
        # Extract per-sentence chrf stats via sacrebleu internal _extract_corpus_statistics
        stats = [chrf2._extract_corpus_statistics([h], [[r]])[0] for h, r in zip(hyps, refs)]
        return np.array(stats, dtype=np.float64)

    def corpus_chrf_from_stats(arr_sum):
        return chrf2._compute_score_from_stats(arr_sum.tolist()).score

    pairs = [
        ("Gemma-2-2B M5-SFT (A) vs Gemma-4-31B-It", "Gemma-2-2B M5-SFT (Proto A)", "Gemma-4-31B-It"),
        ("Gemma-2-2B M5-SFT (B) vs Gemma-4-31B-It", "Gemma-2-2B M5-SFT (Proto B)", "Gemma-4-31B-It"),
        ("Qwen2.5-3B M5-SFT (A) vs Gemma-4-31B-It", "Qwen2.5-3B M5-SFT (Proto A)", "Gemma-4-31B-It"),
        ("Qwen2.5-3B M5-SFT (B) vs Gemma-4-31B-It", "Qwen2.5-3B M5-SFT (Proto B)", "Gemma-4-31B-It"),
    ]
    rng = np.random.default_rng(42)
    B = 10000
    n = len(ref2s)
    boot_idx = rng.integers(0, n, size=(B, n))
    boot_res = {}
    print(f"\nCorpus-level & Sentence-level Paired Bootstrap (B={B}, Ref 2 chrF++):")
    for label, ma, mb in pairs:
        sa = precompute_stats(preds[ma], ref2s)
        sb = precompute_stats(preds[mb], ref2s)
        obs_a = corpus_chrf_from_stats(sa.sum(axis=0))
        obs_b = corpus_chrf_from_stats(sb.sum(axis=0))
        obs_d = obs_a - obs_b
        # Vectorized bootstrap sum
        deltas = np.empty(B)
        for b in range(B):
            idx = boot_idx[b]
            deltas[b] = corpus_chrf_from_stats(sa[idx].sum(axis=0)) - corpus_chrf_from_stats(sb[idx].sum(axis=0))
        ci_lo, ci_hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
        p_corp = float(min(1.0, 2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean())))
        p_corp = max(p_corp, 1.0 / (B + 1))

        # Sentence-level paired bootstrap (B=10,000)
        sent_a = np.array([chrf2.sentence_score(h, [r]).score for h, r in zip(preds[ma], ref2s)])
        sent_b = np.array([chrf2.sentence_score(h, [r]).score for h, r in zip(preds[mb], ref2s)])
        s_diffs = sent_a - sent_b
        s_boot = s_diffs[boot_idx].mean(axis=1)
        s_lo, s_hi = float(np.percentile(s_boot, 2.5)), float(np.percentile(s_boot, 97.5))
        p_sent = float(min(1.0, 2.0 * min((s_boot <= 0).mean(), (s_boot >= 0).mean())))
        p_sent = max(p_sent, 1.0 / (B + 1))

        boot_res[label] = {
            "corpus": {"a": round(obs_a, 2), "b": round(obs_b, 2), "delta": round(obs_d, 2), "ci95": [round(ci_lo, 2), round(ci_hi, 2)], "p": round(p_corp, 5)},
            "sentence": {"a": round(float(sent_a.mean()), 2), "b": round(float(sent_b.mean()), 2), "delta": round(float(s_diffs.mean()), 2), "ci95": [round(s_lo, 2), round(s_hi, 2)], "p": round(p_sent, 5)},
        }
        print(f"  {label}:")
        print(f"    Corpus:   {obs_a:.2f} vs {obs_b:.2f} (delta={obs_d:+.2f}, 95%CI=[{ci_lo:.2f}, {ci_hi:.2f}], p={p_corp:.5f})")
        print(f"    Sentence: {sent_a.mean():.2f} vs {sent_b.mean():.2f} (delta={s_diffs.mean():+.2f}, 95%CI=[{s_lo:.2f}, {s_hi:.2f}], p={p_sent:.5f})")

    return {"domain_table": dom_table, "bootstrap_10k": boot_res}


def check_rm10_item_level_blind() -> Dict[str, Any]:
    print("\n=== RM-10: ITEM-LEVEL (N=200) & QA/MT DISAGGREGATED BLIND STATS ===")
    items = [json.loads(l) for l in (ROOT / "data/human_eval_v2/blind_eval_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    key_raw = json.loads((ROOT / "data/human_eval_v2/blind_eval_key.json").read_text(encoding="utf-8"))
    r1 = {r["blind_id"]: r for r in (json.loads(l) for l in (ROOT / "data/human_eval_v2/blind_ratings_rater_1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    r2 = {r["blind_id"]: r for r in (json.loads(l) for l in (ROOT / "data/human_eval_v2/blind_ratings_rater_2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

    def fam(f): return "Gemma-2-2B" if "gemma" in f.lower() else "Qwen2.5-3B"
    def m5(k): return "A" if "M5" in k["model_a"] else "B"

    slices = [
        ("Gemma-2-2B All", lambda k: fam(k["family"]) == "Gemma-2-2B"),
        ("Gemma-2-2B QA",  lambda k: fam(k["family"]) == "Gemma-2-2B" and k["task"] == "qa"),
        ("Gemma-2-2B MT",  lambda k: fam(k["family"]) == "Gemma-2-2B" and k["task"] == "en_dv"),
        ("Qwen2.5-3B All", lambda k: fam(k["family"]) == "Qwen2.5-3B"),
        ("Qwen2.5-3B QA",  lambda k: fam(k["family"]) == "Qwen2.5-3B" and k["task"] == "qa"),
        ("Qwen2.5-3B MT",  lambda k: fam(k["family"]) == "Qwen2.5-3B" and k["task"] == "en_dv"),
        ("Pooled All",     lambda k: True),
        ("Pooled QA",      lambda k: k["task"] == "qa"),
        ("Pooled MT",      lambda k: k["task"] == "en_dv"),
    ]
    out = {}
    for name, pred_fn in slices:
        W = T = L = 0
        for it in items:
            bid = it["blind_id"]
            k = key_raw[bid]
            if not pred_fn(k): continue
            ms = m5(k)
            s1 = 1 if r1[bid]["preference"] == ms else (-1 if r1[bid]["preference"] != "Tie" else 0)
            s2 = 1 if r2[bid]["preference"] == ms else (-1 if r2[bid]["preference"] != "Tie" else 0)
            tot = s1 + s2
            if tot > 0: W += 1
            elif tot < 0: L += 1
            else: T += 1
        n = W + T + L
        nt = W + L
        ci = s13.wilson_ci_95(W, nt)
        pv = s13.binomial_two_sided_p(W, L)
        out[name] = {
            "N": n, "W": W, "T": T, "L": L,
            "W_pct": round(100*W/n, 1), "T_pct": round(100*T/n, 1), "L_pct": round(100*L/n, 1),
            "non_tie_win_pct": round(100*W/nt, 1) if nt else 0.0,
            "item_wilson_95_ci": list(ci), "binomial_p": pv,
        }
        print(f"  {name:16s} (N={n:3d}): W/T/L = {out[name]['W_pct']:5.1f}/{out[name]['T_pct']:5.1f}/{out[name]['L_pct']:5.1f}% | Non-Tie Win={out[name]['non_tie_win_pct']:5.1f}% CI={ci} | p={pv}")
    return out


def main():
    res = {
        "rm05_gemma_model_type": check_rm05_gemma_model_type(),
        "rm04_normf1_ablation": check_rm04_normf1_ablation(),
        "rm08_truncation_audit": check_rm08_truncation_and_short_targets(),
        "rm09_bootstrap_and_domain": check_rm09_bootstrap_and_domain(),
        "rm10_item_level_blind": check_rm10_item_level_blind(),
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved all Round-2 zero-GPU audits -> {OUT_JSON}")


if __name__ == "__main__":
    main()

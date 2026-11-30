#!/usr/bin/env python3
"""
Reviewer-2 Zero-GPU CPU Audits:
  - M2: Generation-Cap Truncation Audit (N=2,016 EN->DV) for Llama-3.1-70B,
        Qwen-2.5-72B, and Gemma-4-31B.
  - M5: Domain-Split Ref 2 / Dual-Ref MT Table (N=500) across Constitution,
        Presidency News, and Prose & Speeches for 8 open-weights/adapted models.
  - M6: Optional Qwen3 tokenizer Thaana vocabulary audit (U+0780..U+07BF).

Saves all verified outputs to `results/reviewer2_cpu_audits.json`.
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import sacrebleu
from transformers import AutoTokenizer

ROOT = Path("/Users/ubaidhullahhameed/projects/dhivehi-bench-v2")
OUT_JSON = ROOT / "results" / "reviewer2_cpu_audits.json"


def has_loop_50(text: str) -> bool:
    """Loop Rate: >= 50 repeats of an identical 4-gram (char or word)."""
    if not text:
        return False
    # Check both word 4-grams and char 4-grams matching benchmark definition
    words = text.split()
    if len(words) >= 4:
        c = collections.Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
        if c and c.most_common(1)[0][1] >= 50:
            return True
    if len(text) >= 4:
        c2 = collections.Counter(text[i : i + 4] for i in range(len(text) - 3))
        if c2 and c2.most_common(1)[0][1] >= 50:
            return True
    return False


def is_single_sentence(en: str) -> bool:
    # Check sentence count (approximate matching 1,812 single sentences vs 204 paragraphs)
    sents = [s for s in re.split(r"(?<=[.!?])\s+", en.strip()) if s]
    return len(sents) <= 1


def map_domain(raw_domain: str, item_id: str) -> str:
    d = (raw_domain or "").lower()
    if d == "legal":
        return "Constitution"
    if d == "news":
        return "Presidency News"
    return "Prose & Speeches"


def run_m2_truncation_audit(trans_meta: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n================ M2: GENERATION-CAP TRUNCATION AUDIT (N=2,016) ================")
    tok_llama = AutoTokenizer.from_pretrained("unsloth/llama-3-8b", local_files_only=True)
    tok_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", local_files_only=True)
    tok_gemma = AutoTokenizer.from_pretrained("unsloth/gemma-2-2b-it", local_files_only=True)

    models = [
        ("Llama-3.1-70B-Instruct", "translation_llama70b.json", tok_llama, 1024),
        ("Qwen-2.5-72B-Instruct", "translation_qwen72b.json", tok_qwen, 1024),
        ("Gemma-4-31B-It", "translation_gemma4_full.json", tok_gemma, 8192),
    ]

    chrf0 = sacrebleu.metrics.CHRF(word_order=0)
    bleu = sacrebleu.metrics.BLEU()
    out: Dict[str, Any] = {}

    for name, fname, tok, cap in models:
        rows = json.loads((ROOT / "data/v1_repo/results" / fname).read_text(encoding="utf-8"))
        assert len(rows) == 2016
        pred_lens = [len(tok.encode(r.get("prediction") or "", add_special_tokens=False)) for r in rows]
        gold_lens = [len(tok.encode(r.get("target") or "", add_special_tokens=False)) for r in rows]

        hit_cap_exact = [i for i, l in enumerate(pred_lens) if l >= cap - 4]
        gold_over_cap = [i for i, l in enumerate(gold_lens) if l > cap]
        non_trunc_idx = [i for i in range(len(rows)) if pred_lens[i] < cap - 4 and gold_lens[i] <= cap]
        # Gold fits comfortably (<= 512 tokens, so plenty of headroom under 1,024 cap)
        comfy_idx = [i for i in range(len(rows)) if gold_lens[i] <= 512]
        single_sent_idx = [i for i, r in enumerate(rows) if is_single_sentence(r.get("english", ""))]

        def score_subset(indices: List[int]) -> Dict[str, Any]:
            preds = [rows[i].get("prediction") or "" for i in indices]
            refs = [rows[i].get("target") or "" for i in indices]
            loops = sum(1 for p in preds if has_loop_50(p))
            return {
                "n": len(indices),
                "chrf": round(chrf0.corpus_score(preds, [refs]).score, 2),
                "bleu": round(bleu.corpus_score(preds, [refs]).score, 2),
                "loop_rate_pct": round(100.0 * loops / len(indices), 2) if indices else 0.0,
            }

        res = {
            "cap": cap,
            "max_pred_toks": max(pred_lens),
            "max_gold_toks": max(gold_lens),
            "hit_cap_n": len(hit_cap_exact),
            "hit_cap_pct": round(100.0 * len(hit_cap_exact) / len(rows), 2),
            "gold_over_cap_n": len(gold_over_cap),
            "all_2016": score_subset(list(range(len(rows)))),
            "non_truncated": score_subset(non_trunc_idx),
            "gold_le_512_toks": score_subset(comfy_idx),
            "single_sentences": score_subset(single_sent_idx),
        }
        out[name] = res
        print(f"{name} (cap={cap}):")
        print(f"  Hit cap (>={cap-4} toks): {res['hit_cap_n']}/2016 ({res['hit_cap_pct']}%) | gold > cap: {res['gold_over_cap_n']} | max_gold={res['max_gold_toks']}")
        print(f"  All 2,016:        chrF={res['all_2016']['chrf']}, BLEU={res['all_2016']['bleu']}, Loop={res['all_2016']['loop_rate_pct']}%")
        print(f"  Non-truncated:    n={res['non_truncated']['n']}, chrF={res['non_truncated']['chrf']}, BLEU={res['non_truncated']['bleu']}, Loop={res['non_truncated']['loop_rate_pct']}%")
        print(f"  Gold<=512 toks:   n={res['gold_le_512_toks']['n']}, chrF={res['gold_le_512_toks']['chrf']}, BLEU={res['gold_le_512_toks']['bleu']}, Loop={res['gold_le_512_toks']['loop_rate_pct']}%")
        print(f"  Single sentences: n={res['single_sentences']['n']}, chrF={res['single_sentences']['chrf']}, BLEU={res['single_sentences']['bleu']}, Loop={res['single_sentences']['loop_rate_pct']}%")

    return out


def run_m5_domain_split(trans_meta: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n================ M5: DOMAIN-SPLIT N=500 MT DUAL-REF AUDIT ================")
    # Map source_en -> domain from translation.jsonl (exact match)
    en_to_domain: Dict[str, str] = {}
    domain_counts_full = collections.Counter()
    for r in trans_meta:
        en = r["translation"]["en"].strip()
        dom = map_domain(r.get("domain", ""), r.get("id", ""))
        en_to_domain[en] = dom
        domain_counts_full[dom] += 1
    print("Full 2,016 domain counts:", dict(domain_counts_full))

    dual_rows = [json.loads(l) for l in (ROOT / "data/human_eval_v2/trans_dual_ref_500.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(dual_rows) == 500

    # Match each dual_row to its domain + index in translation.jsonl
    en_to_idx = {r["translation"]["en"].strip(): idx for idx, r in enumerate(trans_meta)}
    dual_domains: List[str] = []
    dual_v1_idx: List[int] = []
    for r in dual_rows:
        en = r["source_en"].strip()
        dom = en_to_domain.get(en)
        idx = en_to_idx.get(en, -1)
        if dom is None:
            # fallback substring match
            for k, v in en_to_domain.items():
                if en[:40] in k or k[:40] in en:
                    dom = v
                    idx = en_to_idx[k]
                    break
        dual_domains.append(dom or "Unknown")
        dual_v1_idx.append(idx)

    dom_counts = collections.Counter(dual_domains)
    print("Dual-Ref 500 domain counts:", dict(dom_counts))

    # Load SFT predictions (keyed by id or index)
    def load_sft_preds(fname: str) -> Dict[str, str]:
        p = ROOT / "results/predictions" / fname
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        # inspect keys
        out_map = {}
        for i, r in enumerate(rows):
            pred = r.get("prediction") or r.get("pred") or r.get("generated") or r.get("output") or ""
            key = str(r.get("id", i))
            out_map[key] = pred
            if "source_en" in r:
                out_map[r["source_en"].strip()] = pred
            if "english" in r:
                out_map[r["english"].strip()] = pred
            if "prompt" in r:
                out_map[f"idx_{i}"] = pred
        return out_map, rows

    # Load baseline v1 predictions (indexed by 0..2015)
    def load_v1_preds(fname: str) -> List[str]:
        rows = json.loads((ROOT / "data/v1_repo/results" / fname).read_text(encoding="utf-8"))
        return [r.get("prediction") or "" for r in rows]

    # Check how SFT trans files align with trans_dual_ref_500.jsonl
    sample_sft = [json.loads(l) for l in (ROOT / "results/predictions/sft_gemma2b_M5_SFT_protoB_trans.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print("Sample SFT trans keys:", list(sample_sft[0].keys()), "len:", len(sample_sft))

    chrf2 = sacrebleu.metrics.CHRF(word_order=2)

    sft_specs = [
        ("Gemma-2-2B M5-SFT (Proto B)", "sft_gemma2b_M5_SFT_protoB_trans.jsonl"),
        ("Gemma-2-2B M5-SFT (Proto A)", "sft_gemma2b_M5_SFT_protoA_trans.jsonl"),
        ("Qwen2.5-3B M5-SFT (Proto B)", "sft_qwen3b_M5_SFT_protoB_trans.jsonl"),
        ("Gemma-2-2B M0-SFT (Proto A)", "sft_gemma2b_M0_SFT_protoA_trans.jsonl"),
    ]
    v1_specs = [
        ("Gemma-4-31B-It", "translation_gemma4_full.json"),
        ("Llama-3.1-70B-Instruct", "translation_llama70b.json"),
        ("Gemma-2-27B-It", "translation_gemma27b.json"),
        ("Qwen-2.5-72B-Instruct", "translation_qwen72b.json"),
    ]

    model_preds_500: Dict[str, List[str]] = {}

    for name, fname in sft_specs:
        m, rows = load_sft_preds(fname)
        # Match by id (trans_dual_ref_500 id is index in 0..499 or string id)
        preds = []
        for idx, r in enumerate(dual_rows):
            rid = str(r["id"])
            en = r["source_en"].strip()
            if en in m:
                preds.append(m[en])
            elif rid in m:
                preds.append(m[rid])
            else:
                preds.append(rows[int(rid)].get("prediction", "") if rid.isdigit() and int(rid) < len(rows) else "")
        model_preds_500[name] = preds

    for name, fname in v1_specs:
        all_preds = load_v1_preds(fname)
        preds = [all_preds[idx] if idx >= 0 else "" for idx in dual_v1_idx]
        model_preds_500[name] = preds

    domains_order = ["Constitution", "Presidency News", "Prose & Speeches"]
    results: Dict[str, Any] = {"domain_counts": dict(dom_counts), "models": {}}

    for name, preds in model_preds_500.items():
        ref1s = [r["ref1_dv"] for r in dual_rows]
        ref2s = [r["ref2_dv"] for r in dual_rows]
        all_r2 = round(chrf2.corpus_score(preds, [ref2s]).score, 2)
        all_dual = round(chrf2.corpus_score(preds, [ref1s, ref2s]).score, 2)
        mres: Dict[str, Any] = {"All_500": {"ref2": all_r2, "dual": all_dual}}

        for dom in domains_order:
            idxs = [i for i, d in enumerate(dual_domains) if d == dom]
            p_sub = [preds[i] for i in idxs]
            r1_sub = [ref1s[i] for i in idxs]
            r2_sub = [ref2s[i] for i in idxs]
            mres[dom] = {
                "n": len(idxs),
                "ref2": round(chrf2.corpus_score(p_sub, [r2_sub]).score, 2),
                "dual": round(chrf2.corpus_score(p_sub, [r1_sub, r2_sub]).score, 2),
            }
        results["models"][name] = mres
        print(
            f"{name:30s} | All: {all_r2:5.2f}/{all_dual:5.2f} | "
            f"Const: {mres['Constitution']['ref2']:5.2f}/{mres['Constitution']['dual']:5.2f} | "
            f"News: {mres['Presidency News']['ref2']:5.2f}/{mres['Presidency News']['dual']:5.2f} | "
            f"Prose: {mres['Prose & Speeches']['ref2']:5.2f}/{mres['Prose & Speeches']['dual']:5.2f}"
        )

    return results


def run_m6_qwen3_check() -> Dict[str, Any]:
    print("\n================ M6: OPTIONAL QWEN3 TOKENIZER AUDIT ================")
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
        vocab = tok.get_vocab()
        thaana_single, thaana_multi = [], []
        for tok_str, tid in vocab.items():
            # decode single token
            dec = tok.decode([tid])
            th_chars = [c for c in dec if 0x0780 <= ord(c) <= 0x07BF]
            if len(th_chars) == 1 and len(dec.strip()) == 1:
                thaana_single.append(dec)
            elif len(th_chars) >= 2:
                thaana_multi.append(dec)
        res = {
            "model": "Qwen/Qwen3-8B",
            "vocab_size": len(vocab),
            "thaana_single_char_tokens": len(thaana_single),
            "thaana_multi_char_merges": len(thaana_multi),
            "single_examples": thaana_single[:15],
            "multi_examples": thaana_multi[:15],
        }
        print("Qwen3-8B audit:", res)
        return res
    except Exception as e:
        print("Qwen3-8B unavailable (skipping cleanly):", e)
        return {"skipped": True, "reason": str(e)}


def main():
    trans_meta = [
        json.loads(l)
        for l in (ROOT / "data/v1_repo/translation/translation.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    res = {
        "m2_truncation_audit": run_m2_truncation_audit(trans_meta),
        "m5_domain_split_mt": run_m5_domain_split(trans_meta),
        "m6_qwen3_tokenizer": run_m6_qwen3_check(),
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved all audits to {OUT_JSON}")


if __name__ == "__main__":
    main()

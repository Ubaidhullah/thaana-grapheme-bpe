#!/usr/bin/env python3
r"""
Compute:
  1. Exact token-frequency stats of naive_bpe_8192/tokenizer_naive.json (Table 11 single-char fili vs
     Table 12 fili-initial detached tokens, resolving R10 across 5,220 items & 8,106 held-out segments).
  2. Full N=500 QA audits over results/predictions/dual500_*_qa.jsonl:
     - Table 25 (tab:qa_sensitivity) N=500 / N_clean=464 for all adapted + baseline models
     - Table 26 (tab:bootstrap_ci) N=500 QA paired bootstrap tests (B=10,000) + Holm-Bonferroni (18 & 19 tests)
     - R7 N=500 QA Type II fili paired bootstrap (M5-SFT vs M6-SFT, Proto A & Proto B)
     - R9 N=500 QA mean word lengths & Table 24 N=500 Gemma-2-2B M5-SFT Proto B scores
Saves to results/round3_cpu_qa500_naive.json.
"""
import importlib.util
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from sacrebleu.metrics import CHRF
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
import os
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


wp3 = _load("wp3", "06_train_stage1_stage2.py")
tax07 = _load("tax07", "07_automated_error_taxonomy.py")
eval08 = _load("eval08", "08_multiref_norm_eval.py")
sp10 = _load("sp10", "10_test_sentencepiece_unigram.py")
hum13 = _load("hum13", "13_score_expanded_human_eval.py")
r30 = _load("r30", "30_run_round3_cpu_audits.py")

FILI_SET = set(chr(c) for c in range(0x07A6, 0x07B1))


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def audit_naive_tokenizer() -> Dict[str, Any]:
    tok = Tokenizer.from_file(str(ROOT / "results/tokenizers/naive_bpe_8192/tokenizer_naive.json"))
    pua_tok = Tokenizer.from_file(str(ROOT / "results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json"))
    _, decode_pua = sp10.build_pua_codec()
    encode_pua, _ = sp10.build_pua_codec()

    # Load 5,220 benchmark strings exactly as sp10 / 03
    texts = sp10.load_heldout_dhivehi_bench()

    def scan_tok(tokenizer, is_pua: bool) -> Dict[str, Any]:
        tot_tok = 0
        tot_words = 0
        tot_chars = 0
        tot_fili = 0
        single_char_fili = 0
        fili_initial_tok = 0
        byte_tok = 0
        for txt in texts:
            tot_words += len(txt.split())
            tot_chars += len(txt)
            tot_fili += sum(1 for c in txt if c in FILI_SET)
            enc_in = encode_pua(txt) if is_pua else txt
            pieces = tokenizer.encode(enc_in).tokens
            if is_pua:
                pieces = [decode_pua(p) for p in pieces]
            for p in pieces:
                tot_tok += 1
                p_clean = p.lstrip("▁ ")
                if not p_clean:
                    continue
                if len(p_clean) == 1 and p_clean in FILI_SET:
                    single_char_fili += 1
                if p_clean[0] in FILI_SET:
                    fili_initial_tok += 1
                if "<0x" in p_clean:
                    byte_tok += 1
        return {
            "n_items": len(texts),
            "total_tokens": tot_tok,
            "fertility": round(tot_tok / max(tot_words, 1), 3),
            "single_char_fili_tokens": single_char_fili,
            "single_char_fili_pct": round(100.0 * single_char_fili / max(tot_tok, 1), 3),
            "fili_initial_tokens": fili_initial_tok,
            "fili_initial_tok_pct": round(100.0 * fili_initial_tok / max(tot_tok, 1), 3),
            "fili_initial_char_pct": round(100.0 * fili_initial_tok / max(tot_fili, 1), 3),
        }

    return {
        "bench_5220_naive_bpe": scan_tok(tok, False),
        "bench_5220_grapheme_pua": scan_tok(pua_tok, True),
    }


def audit_qa500() -> Dict[str, Any]:
    qa_gold = load_jsonl(ROOT / "data/human_eval_v2/qa_dual_ref_500.jsonl")
    mt_gold = load_jsonl(ROOT / "data/human_eval_v2/trans_dual_ref_500.jsonl")
    clean_ids = {str(r["id"]) for r in qa_gold if not r.get("defect_tags")}
    all_ids = [str(r["id"]) for r in qa_gold]
    gold_by_id = {str(r["id"]): r for r in qa_gold}

    flags = Counter(tuple(r.get("defect_tags") or []) for r in qa_gold)
    # Also check how scripts/28 or qa_sensitivity identified the 36 flagged items
    def load_dual500_map(fn: str) -> Dict[str, str]:
        rows = load_jsonl(ROOT / "results/predictions" / fn)
        return {str(r["id"]): str(r["prediction"]) for r in rows}

    def load_sft446_map(fn: str) -> Dict[str, str]:
        rows = load_jsonl(ROOT / "results/predictions" / fn)
        return {str(r["id"]): str(r["prediction"]) for r in rows}

    # Baselines full 500
    def load_v1_qa(fn: str) -> Dict[str, str]:
        rows = json.loads((ROOT / "data/v1_repo/results" / fn).read_text(encoding="utf-8"))
        by_q = {str(r.get("question", "")).strip(): str(r.get("prediction", "")) for r in rows}
        return {str(r["id"]): by_q[(r.get("question_original") or r["question"]).strip()] for r in qa_gold}

    models_qa = {
        "Gemma-4-31B-It": load_v1_qa("squad_gemma4_full.json"),
        "Gemma-2-2B M5-SFT (Proto B)": load_dual500_map("dual500_gemma2b_M5_SFT_protoB_qa.jsonl"),
        "Gemma-2-2B M5-SFT (Proto A)": load_dual500_map("dual500_gemma2b_M5_SFT_protoA_qa.jsonl"),
        "Gemma-2-2B M6-SFT (Proto A)": load_dual500_map("dual500_gemma2b_M6_SFT_protoA_qa.jsonl"),
        "Gemma-2-2B M6-SFT (Proto B)": load_dual500_map("dual500_gemma2b_M6_SFT_protoB_qa.jsonl"),
        "Qwen2.5-3B M2-SFT (Proto B)": load_dual500_map("dual500_qwen3b_M2_SFT_protoB_qa.jsonl"),
        "Qwen2.5-3B M5-SFT (Proto B)": load_dual500_map("dual500_qwen3b_M5_SFT_protoB_qa.jsonl"),
        "Qwen2.5-3B M2-SFT (Proto A)": load_dual500_map("dual500_qwen3b_M2_SFT_protoA_qa.jsonl"),
        "Qwen2.5-3B M5-SFT (Proto A)": load_dual500_map("dual500_qwen3b_M5_SFT_protoA_qa.jsonl"),
        "Gemma-2-2B M5-Stage2": load_dual500_map("dual500_gemma2b_M5_stage2_protoA_qa.jsonl"),
        "Gemma-2-2B M0-SFT (Proto A)": load_dual500_map("dual500_gemma2b_M0_SFT_protoA_qa.jsonl"),
        "Qwen2.5-3B M5-Stage2": load_dual500_map("dual500_qwen3b_M5_stage2_protoA_qa.jsonl"),
        "Gemma-3-270M-ctx (Proto A)": load_sft446_map("sft_gemma3_270m_eval_only_protoA_qa.jsonl"),
        "Llama-3.1-70B-Instruct": load_v1_qa("squad_llama70b.json"),
        "Gemma-2-2B M0-SFT (Proto B)": load_dual500_map("dual500_gemma2b_M0_SFT_protoB_qa.jsonl"),
        "Qwen-2.5-72B-Instruct": load_v1_qa("squad_qwen72b.json"),
        "Gemma-2-27B-It": load_v1_qa("squad_gemma27b.json"),
        "Qwen2.5-3B M0-SFT (Proto B)": load_dual500_map("dual500_qwen3b_M0_SFT_protoB_qa.jsonl"),
        "Qwen2.5-3B M0-SFT (Proto A)": load_dual500_map("dual500_qwen3b_M0_SFT_protoA_qa.jsonl"),
    }

    # Check exact defect keys in qa_dual_ref_500.jsonl
    sample_flags = Counter(
        tuple(sorted((k, str(r.get(k))) for k in r if "defect" in k or "flag" in k or "quality" in k or "typo" in k))
        for r in qa_gold
    )

    def eval_slice(pm: Dict[str, str], ids: List[str]) -> Dict[str, float]:
        r1s, r2s, dus, exs = [], [], [], []
        for i in ids:
            if i not in pm:
                continue
            r = gold_by_id[i]
            f1 = wp3.compute_dhivehi_norm_f1(pm[i], r["ref1"])
            f2 = wp3.compute_dhivehi_norm_f1(pm[i], r["ref2"])
            e1 = hum13.exact_surface_f1(pm[i], r["ref1"])
            e2 = hum13.exact_surface_f1(pm[i], r["ref2"])
            r1s.append(f1)
            r2s.append(f2)
            dus.append(max(f1, f2))
            exs.append(max(e1, e2))
        n = len(dus)
        return {
            "n": n,
            "ref1": round(sum(r1s) / n, 2),
            "ref2": round(sum(r2s) / n, 2),
            "dual": round(sum(dus) / n, 2),
            "dual_exact": round(sum(exs) / n, 2),
            "mean_words": round(sum(len(pm[i].split()) for i in ids if i in pm) / n, 2),
        }

    defect_ids = {str(r["id"]) for r in qa_gold if r.get("defect_tags")}
    clean_ids_list = [i for i in all_ids if i not in defect_ids]

    sens = {}
    for mname, pm in models_qa.items():
        full_s = eval_slice(pm, all_ids)
        clean_s = eval_slice(pm, clean_ids_list)
        sens[mname] = {
            "full": full_s,
            "clean": clean_s,
            "delta_dual": round(clean_s["dual"] - full_s["dual"], 2),
        }

    # N=500 QA Paired Bootstraps (B=10,000) & M5 vs M6 exploratory
    def vec_qa(pm: Dict[str, str]) -> Dict[str, List[float]]:
        r2, du, fili = [], [], []
        for i in all_ids:
            r = gold_by_id[i]
            f1 = wp3.compute_dhivehi_norm_f1(pm[i], r["ref1"])
            f2 = wp3.compute_dhivehi_norm_f1(pm[i], r["ref2"])
            r2.append(f2)
            du.append(max(f1, f2))
            fili.append(100.0 if tax07.has_orphaned_or_stacked_fili(unicodedata.normalize("NFC", pm[i])) else 0.0)
        return {"r2": r2, "du": du, "fili": fili}

    v_g2_m0_a = vec_qa(models_qa["Gemma-2-2B M0-SFT (Proto A)"])
    v_g2_m0_b = vec_qa(models_qa["Gemma-2-2B M0-SFT (Proto B)"])
    v_g2_m5_a = vec_qa(models_qa["Gemma-2-2B M5-SFT (Proto A)"])
    v_g2_m5_b = vec_qa(models_qa["Gemma-2-2B M5-SFT (Proto B)"])
    v_g2_m6_a = vec_qa(models_qa["Gemma-2-2B M6-SFT (Proto A)"])
    v_g2_m6_b = vec_qa(models_qa["Gemma-2-2B M6-SFT (Proto B)"])
    v_q3_m0_a = vec_qa(models_qa["Qwen2.5-3B M0-SFT (Proto A)"])
    v_q3_m2_a = vec_qa(models_qa["Qwen2.5-3B M2-SFT (Proto A)"])
    v_q3_m5_a = vec_qa(models_qa["Qwen2.5-3B M5-SFT (Proto A)"])

    qa_boot_10k = {
        "qa_g2_m5_vs_m0_a_r2": r30.paired_boot(v_g2_m5_a["r2"], v_g2_m0_a["r2"], 10000),
        "qa_g2_m5_vs_m0_a_du": r30.paired_boot(v_g2_m5_a["du"], v_g2_m0_a["du"], 10000),
        "qa_g2_m5_vs_m0_b_r2": r30.paired_boot(v_g2_m5_b["r2"], v_g2_m0_b["r2"], 10000),
        "qa_g2_m5_vs_m0_b_du": r30.paired_boot(v_g2_m5_b["du"], v_g2_m0_b["du"], 10000),
        "qa_q3_m5_vs_m0_a_r2": r30.paired_boot(v_q3_m5_a["r2"], v_q3_m0_a["r2"], 10000),
        "qa_q3_m5_vs_m0_a_du": r30.paired_boot(v_q3_m5_a["du"], v_q3_m0_a["du"], 10000),
        "qa_q3_m5_vs_m2_a_r2": r30.paired_boot(v_q3_m5_a["r2"], v_q3_m2_a["r2"], 10000),
        "qa_q3_m5_vs_m2_a_du": r30.paired_boot(v_q3_m5_a["du"], v_q3_m2_a["du"], 10000),
        "qa_g2_m5_vs_m6_a_r2_expl": r30.paired_boot(v_g2_m5_a["r2"], v_g2_m6_a["r2"], 10000),
        "qa_g2_m5_vs_m6_b_r2_expl": r30.paired_boot(v_g2_m5_b["r2"], v_g2_m6_b["r2"], 10000),
        "qa_g2_m5_vs_m6_a_du_expl": r30.paired_boot(v_g2_m5_a["du"], v_g2_m6_a["du"], 10000),
        "qa_g2_m5_vs_m6_b_du_expl": r30.paired_boot(v_g2_m5_b["du"], v_g2_m6_b["du"], 10000),
        "qa_g2_m5_vs_m6_a_fili": r30.paired_boot(v_g2_m5_a["fili"], v_g2_m6_a["fili"], 10000),
        "qa_g2_m5_vs_m6_b_fili": r30.paired_boot(v_g2_m5_b["fili"], v_g2_m6_b["fili"], 10000),
    }

    # Combine with MT 10k tests from round3_cpu_audits.json for exact 18-test & 19-test Holm-Bonferroni on N=500 everywhere
    cpu30 = json.loads((ROOT / "results/round3_cpu_audits.json").read_text(encoding="utf-8"))
    mt_tests = {k: v for k, v in cpu30["r6_clusters_and_table26"]["primary_tests_10k"].items() if k.startswith("mt_")}
    qa_primary_8 = {k: v for k, v in qa_boot_10k.items() if not k.endswith("_expl") and not k.endswith("_fili")}
    all_19_p = {**{k: v["p_value"] for k, v in qa_primary_8.items()}, **{k: v["p_value"] for k, v in mt_tests.items()}}
    all_18_p = {k: p for k, p in all_19_p.items() if k != "mt_g2_m5_a_vs_g4_r2"}
    holm18 = r30.holm_bonferroni(all_18_p)
    holm19 = r30.holm_bonferroni(all_19_p)

    # Also M5-SFT (Proto B) Table 24 sensitivity row on N=500
    t24_m5b_500 = {}
    for vname, sfx in [
        ("exact_surface", []),
        ("cleanup_only_nowin", []),
        ("window_cleanup_0sfx", []),
        ("norm_7sfx_nowin", r30.SUFFIXES),
        ("full_normf1_7sfx", r30.SUFFIXES),
        ("leave_out_eve", [s for s in r30.SUFFIXES if s != "އެވެ"]),
        ("leave_out_akee", [s for s in r30.SUFFIXES if s != "އަކީ"]),
        ("leave_out_thah", [s for s in r30.SUFFIXES if s != "ތައް"]),
        ("leave_out_case4", [s for s in r30.SUFFIXES if s not in ("ގައި", "އަށް", "ގެ", "ން")]),
    ]:
        pm = models_qa["Gemma-2-2B M5-SFT (Proto B)"]
        vals = [
            max(r30.score_variant_qa(pm[i], gold_by_id[i]["ref1"], vname, sfx), r30.score_variant_qa(pm[i], gold_by_id[i]["ref2"], vname, sfx))
            for i in all_ids
        ]
        t24_m5b_500[vname] = round(sum(vals) / len(vals), 2)

    return {
        "n_qa_total": len(all_ids),
        "n_qa_clean": len(clean_ids_list),
        "flag_keys_seen": {str(k): v for k, v in sample_flags.items()},
        "table25_qa500_sensitivity": sens,
        "qa_boot_10k": qa_boot_10k,
        "holm18_p_adj": holm18,
        "holm19_p_adj": holm19,
        "table24_m5b_500": t24_m5b_500,
    }


def main() -> None:
    out = {
        "naive_tokenizer_r10": audit_naive_tokenizer(),
        "qa500_audits": audit_qa500(),
    }
    out_p = ROOT / "results/round3_cpu_qa500_naive.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_p}")
    print(json.dumps(out["naive_tokenizer_r10"], indent=2))
    print("QA Clean count:", out["qa500_audits"]["n_qa_clean"], "flags:", out["qa500_audits"]["flag_keys_seen"])
    print("Table 24 M5-SFT B (500):", out["qa500_audits"]["table24_m5b_500"])


if __name__ == "__main__":
    main()

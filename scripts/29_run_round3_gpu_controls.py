#!/usr/bin/env python3
"""
Round-3 Comprehensive AutoDL RTX 4090 GPU Controls (saves progressively to results/round3_gpu_controls.json):
  1A. Complete missing 54 Dual-Reference QA items across saved SFT / Stage-2 checkpoints (unify N=446 -> N=500).
  1B. Inference-time legacy-fili logit masking check on Gemma-2-2B M5-SFT (MT N=500 + QA N=500).
  1C. Matched Constitutional Ref 1 vs. offline Nov 2026 Ref 2 (n=163) Min-20% audit across cached base models.
  1D. Regime I Naive Unconstrained BPE (+8k) + FOCUS + Stage 1 + SFT Control on Qwen2.5-3B-Instruct (M6-SFT):
      Dual-Ref MT/QA (Proto A & B), Reverse DV->EN, Exact MCQ (LogProb & Gen), ARC-Challenge & HellaSwag.
  1E. Untruncated <|im_end|>-preserving Qwen2.5-3B M0-SFT diagnostic control (max_len=1024, zero EOS starvation).
  1F. De-confounded Section 6 Mechanistic Probe (word-grouped, last-token, & mean pooling with per-item hits;
      L8-13 & Late attention entropy; active pre-EOS Pillar 4 S_t & EOS termination rate) on Qwen3B & Gemma2B.

Safe resume: checks results/round3_gpu_controls.json and existing files so interrupted runs skip finished sub-tasks.
"""
import collections
import glob
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sacrebleu.metrics import BLEU, CHRF

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / "scripts" / rel))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mink02 = _load("mink02", "02_mink_contamination_audit.py")
wp3 = _load("wp3", "06_train_stage1_stage2.py")
tax07 = _load("tax07", "07_automated_error_taxonomy.py")
sft09 = _load("sft09", "09_train_sft_comparison.py")
ext14 = _load("ext14", "14_run_extended_ablations.py")
probe15 = _load("probe15", "15_deep_mechanistic_probing.py")
m6_24 = _load("m6_24", "24_run_m6_naive_bpe_control.py")
eng25 = _load("eng25", "25_run_english_retention_probe.py")

CHRF2 = CHRF(word_order=2)
BLEU_METRIC = BLEU()
DEFAULT_CLITICS = ["ގައި", "ގެ", "އަށް", "އިން", "ތައް", "ތަކުގެ", "އަކީ", "އެކެވެ", "ވެސް"]

OUT_JSON = ROOT / "results/round3_gpu_controls.json"


def resolve_snapshot(pattern: str) -> Optional[str]:
    matches = sorted(glob.glob(pattern))
    if not matches:
        return None
    for m in matches:
        if Path(m).is_dir():
            return m
    return matches[0]


GEMMA2B_PATH = resolve_snapshot("/root/autodl-fs/models/models/LLM-Research--gemma-2-2b-it/snapshots/*")
GEMMA9B_PATH = resolve_snapshot("/root/autodl-fs/models/models/LLM-Research--gemma-2-9b-it/snapshots/*")
QWEN3B_PATH = resolve_snapshot("/root/autodl-tmp/hf_cache/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/*")
QWEN7B_PATH = resolve_snapshot("/root/autodl-fs/models/models/Qwen--Qwen2.5-7B-Instruct/snapshots/*")
LLAMA3B_PATH = resolve_snapshot("/root/autodl-tmp/hf_cache/hub/models--unsloth--Llama-3.2-3B-Instruct/snapshots/*")
LLAMA8B_PATH = resolve_snapshot("/root/autodl-fs/models/models/LLM-Research--Meta-Llama-3.1-8B-Instruct/snapshots/*")


def load_json_safe(p: Path) -> Dict[str, Any]:
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_progress(data: Dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Progress] Updated -> {OUT_JSON}", flush=True)


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_any_checkpoint(
    base_model_path: str,
    model_tag: str,
    variant: str,
    use_4bit: bool = True,
    need_attentions: bool = False,
):
    """Unified loader for M0, M0_SFT, M0_SFT_untrunc, M2_SFT, M5_stage2, M5_SFT, and M6_SFT."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    is_gemma = "gemma" in model_tag.lower() or "gemma" in base_model_path.lower()
    is_llama = "llama" in model_tag.lower() or "llama" in base_model_path.lower()
    base_tok = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
    load_kw: Dict[str, Any] = {"local_files_only": True, "device_map": "auto"}
    if is_gemma or need_attentions:
        load_kw["attn_implementation"] = "eager"
    if use_4bit and variant != "M0":
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kw["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kw)
    orig_vocab, hidden_dim = model.get_input_embeddings().weight.shape

    pieces: List[str] = []
    ablation_id = "M0"
    is_naive = "M6" in variant
    tok_path = (
        ROOT / "results/tokenizers/naive_bpe_8192/tokenizer_naive.json"
        if is_naive
        else ROOT / "results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json"
    )

    ckpt_dir = (
        ROOT / "results/checkpoints" / f"{model_tag}_M5_stage2"
        if variant == "M5_stage2"
        else ROOT / "results/checkpoints" / f"sft_{model_tag}_{variant}"
    )

    if variant in ("M2_SFT", "M5_stage2", "M5_SFT", "M6_SFT"):
        ablation_id = "M2" if "M2" in variant else "M5"
        init_name = "mean" if "M2" in variant else ("naive_focus" if is_naive else "focus_tokalign")
        init_ckpt = torch.load(ROOT / f"results/checkpoints/{model_tag}_init_{init_name}/grafted_embeddings.pt", map_location="cpu")
        pieces = list(init_ckpt["pieces"])
        num_new = len(pieces)
        emb_file = ckpt_dir / ("grafted_stage2.pt" if variant == "M5_stage2" else "grafted_sft.pt")
        emb_ckpt = torch.load(emb_file, map_location="cpu")

        orig_in = model.get_input_embeddings().weight.data.clone()
        orig_out = model.get_output_embeddings().weight.data.clone()
        if is_gemma and getattr(model.config, "tie_word_embeddings", True):
            model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
            with torch.no_grad():
                model.get_input_embeddings().weight.data[:orig_vocab] = orig_in
                model.get_input_embeddings().weight.data[orig_vocab:] = emb_ckpt["in_emb"].to(
                    orig_in.device, dtype=orig_in.dtype
                )
            model.tie_weights()
        else:
            model.config.tie_word_embeddings = False
            model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
            new_lm = nn.Linear(
                hidden_dim, orig_vocab + num_new, bias=False, device=orig_out.device, dtype=orig_out.dtype
            )
            with torch.no_grad():
                model.get_input_embeddings().weight.data[:orig_vocab] = orig_in
                model.get_input_embeddings().weight.data[orig_vocab:] = emb_ckpt["in_emb"].to(
                    orig_in.device, dtype=orig_in.dtype
                )
                new_lm.weight.data[:orig_vocab] = orig_out
                new_lm.weight.data[orig_vocab:] = emb_ckpt["out_emb"].to(orig_out.device, dtype=orig_out.dtype)
            model.set_output_embeddings(new_lm)

    if variant in ("M0_SFT", "M0_SFT_untrunc") and (ckpt_dir / "m0_emb.pt").exists():
        m0_emb = torch.load(ckpt_dir / "m0_emb.pt", map_location="cpu")
        in_mod = model.get_input_embeddings()
        out_mod = model.get_output_embeddings()
        with torch.no_grad():
            in_mod.weight.data = m0_emb["in_emb"].to(in_mod.weight.device, dtype=in_mod.weight.dtype)
            if out_mod is not None and out_mod.weight is not in_mod.weight and "out_emb" in m0_emb:
                out_mod.weight.data = m0_emb["out_emb"].to(out_mod.weight.device, dtype=out_mod.weight.dtype)

    if variant != "M0":
        lora_file = ckpt_dir / "lora_adapters.pt"
        if lora_file.exists():
            wp3.inject_lora_adapters(
                model, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], r=16, alpha=32
            )
            lora_sd = torch.load(lora_file, map_location=model.device)
            model.load_state_dict(lora_sd, strict=False)

    out_mod = model.get_output_embeddings()
    if out_mod is not None:
        out_mod.register_forward_pre_hook(lambda m, a: (a[0].to(out_mod.weight.dtype),) + a[1:])

    model.eval()
    if is_naive:
        htok = m6_24.NaiveHybridGraftedTokenizer(
            base_tok, orig_vocab, pieces, tok_path, is_llama=is_llama, is_gemma=is_gemma
        )
    else:
        htok = wp3.HybridGraftedTokenizer(
            base_tok, ablation_id, orig_vocab, pieces, tok_path, is_llama=is_llama, is_gemma=is_gemma
        )
    return model, base_tok, htok, orig_vocab


def score_taxonomy_split(hyps: List[str], refs: List[str]) -> Dict[str, Any]:
    n = max(len(hyps), 1)
    c_loc, c_per, c_fili, c_utf, c_sfx, c_leak, c_hleak, c_val = 0, 0, 0, 0, 0, 0, 0, 0
    for h, r in zip(hyps, refs):
        res = tax07.analyze_thaana_item(h, r, DEFAULT_CLITICS)
        ml = res["multilabel"]
        c_loc += int(ml["Type_I_Local_Loop"])
        c_per += int(ml["Type_I_Persistent_Loop"])
        c_fili += int(ml["Type_II_Orphaned_Stacked_Fili"])
        c_utf += int(ml["Type_III_UTF8_Byte_Corruption"])
        c_sfx += int(ml["Type_IV_Suffix_Detachment"])
        c_leak += int(ml["Type_V_Any_Script_Leakage"])
        c_hleak += int(ml["Type_V_Heavy_Script_Leakage"])
        c_val += int(not ml["Any_Orthographic_Or_Loop_Defect"])
    return {
        "n": len(hyps),
        "type1_local_loop_pct": round(100.0 * c_loc / n, 2),
        "type1_persistent_loop_pct": round(100.0 * c_per / n, 2),
        "type2_orphaned_fili_pct": round(100.0 * c_fili / n, 2),
        "type3_utf8_corrupt_pct": round(100.0 * c_utf / n, 2),
        "type4_suffix_detach_pct": round(100.0 * c_sfx / n, 2),
        "type5_any_leak_pct": round(100.0 * c_leak / n, 2),
        "type5_heavy_leak_pct": round(100.0 * c_hleak / n, 2),
        "struct_valid_pct": round(100.0 * c_val / n, 2),
    }


def score_mt_full(hyps: List[str], ref1s: List[str], ref2s: List[str]) -> Dict[str, Any]:
    s1 = [CHRF2.sentence_score(h, [r]).score for h, r in zip(hyps, ref1s)]
    s2 = [CHRF2.sentence_score(h, [r]).score for h, r in zip(hyps, ref2s)]
    return {
        "n": len(hyps),
        "corpus_ref1_chrfpp": round(CHRF2.corpus_score(hyps, [ref1s]).score, 2),
        "corpus_ref2_chrfpp": round(CHRF2.corpus_score(hyps, [ref2s]).score, 2),
        "corpus_dual_sb_chrfpp": round(CHRF2.corpus_score(hyps, [ref1s, ref2s]).score, 2),
        "sent_ref1_chrfpp": round(sum(s1) / len(s1), 2),
        "sent_ref2_chrfpp": round(sum(s2) / len(s2), 2),
        "sent_dual_max_chrfpp": round(sum(max(a, b) for a, b in zip(s1, s2)) / len(s1), 2),
    }


def score_qa_full(hyps: List[str], ref1s: List[str], ref2s: List[str]) -> Dict[str, Any]:
    f1_1 = [wp3.compute_dhivehi_norm_f1(h, r) for h, r in zip(hyps, ref1s)]
    f1_2 = [wp3.compute_dhivehi_norm_f1(h, r) for h, r in zip(hyps, ref2s)]
    du = [max(a, b) for a, b in zip(f1_1, f1_2)]
    ex1 = [wp3.compute_f1_pair(h.split(), r.split()) for h, r in zip(hyps, ref1s)]
    ex2 = [wp3.compute_f1_pair(h.split(), r.split()) for h, r in zip(hyps, ref2s)]
    ex_du = [max(a, b) for a, b in zip(ex1, ex2)]
    n = len(hyps)
    return {
        "n": n,
        "ref1_normf1": round(sum(f1_1) / n, 2),
        "ref2_normf1": round(sum(f1_2) / n, 2),
        "dual_max_normf1": round(sum(du) / n, 2),
        "dual_exact_f1": round(sum(ex_du) / n, 2),
    }


def eval_on_dual500_mt_qa(
    model,
    htok,
    device: torch.device,
    pred_prefix: Path,
    batch_size: int = 32,
    banned_logit_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Evaluate MT Dual-Ref 500 & QA Dual-Ref 500 under Protocol A & Protocol B."""
    mt_gold = load_jsonl(ROOT / "data/human_eval_v2/trans_dual_ref_500.jsonl")
    qa_gold = load_jsonl(ROOT / "data/human_eval_v2/qa_dual_ref_500.jsonl")
    squad_by_id = {str(r["id"]): r for r in load_jsonl(ROOT / "data/v1_repo/context_qa/data/dhivehi_squad.jsonl")}

    mt_prompts = [htok.format_chat(f"Translate English to Dhivehi: {r['source_en']}") for r in mt_gold]
    qa_prompts = []
    for r in qa_gold:
        sr = squad_by_id.get(str(r["id"]), r)
        ctx = (sr.get("context") or r.get("context") or "")[:450]
        q = sr.get("question") or r["question"]
        qa_prompts.append(htok.format_chat(f"ލިޔުން: {ctx}\nސުވާލު: {q}"))

    def gen_with_optional_ban(prompts: List[str], rep_pen: float, ngr: int) -> List[Tuple[str, List[int]]]:
        if not banned_logit_ids:
            return sft09.batched_greedy_generate_proto(
                model, lambda s: htok.encode(s, max_len=384, append_eos=False), htok.decode,
                htok.pad_id, htok.stop_ids, prompts, device, batch_size=batch_size,
                max_new_tokens=128, repetition_penalty=rep_pen, no_repeat_ngram_size=ngr,
            )
        # Custom decoding loop applying logit ban before argmax
        ban_tensor = torch.tensor(banned_logit_ids, dtype=torch.long, device=device)
        out_res: List[Tuple[str, List[int]]] = []
        with torch.no_grad():
            for st in range(0, len(prompts), batch_size):
                bp = prompts[st : st + batch_size]
                encs = [htok.encode(p, max_len=384, append_eos=False) for p in bp]
                ml = max(len(x) for x in encs)
                bs = len(encs)
                inp = torch.full((bs, ml), htok.pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for i, seq in enumerate(encs):
                    inp[i, ml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                    msk[i, ml - len(seq) :] = 1
                fin = torch.zeros(bs, dtype=torch.bool, device=device)
                seqs: List[List[int]] = [[] for _ in range(bs)]
                pkv = None
                ci, cm = inp, msk
                for _ in range(128):
                    try:
                        out = model(input_ids=ci, attention_mask=cm, past_key_values=pkv, use_cache=True, logits_to_keep=1)
                    except TypeError:
                        out = model(input_ids=ci, attention_mask=cm, past_key_values=pkv, use_cache=True)
                    pkv = out.past_key_values
                    logits = sft09.apply_repetition_and_ngram_constraints(out.logits[:, -1, :].float(), seqs, rep_pen, ngr)
                    logits[:, ban_tensor] = -float("inf")
                    nxt = torch.argmax(logits, dim=-1)
                    for i in range(bs):
                        if not fin[i]:
                            tid = int(nxt[i].item())
                            if tid in htok.stop_ids:
                                fin[i] = True
                            else:
                                seqs[i].append(tid)
                    if fin.all():
                        break
                    ci = nxt.unsqueeze(-1)
                    cm = torch.cat([cm, (~fin).long().unsqueeze(-1)], dim=1)
                for s in seqs:
                    out_res.append((htok.decode(s), s))
        return out_res

    res: Dict[str, Any] = {}
    pred_prefix.parent.mkdir(parents=True, exist_ok=True)
    for tag, rep_pen, ngr in [("protoA", 1.0, 0), ("protoB", 1.15, 3)]:
        mt_gens = gen_with_optional_ban(mt_prompts, rep_pen, ngr)
        qa_gens = gen_with_optional_ban(qa_prompts, rep_pen, ngr)
        mt_hyps = [p for p, _ in mt_gens]
        qa_hyps = [p for p, _ in qa_gens]

        with open(f"{pred_prefix}_{tag}_trans.jsonl", "w", encoding="utf-8") as ft:
            for r, (ptxt, gids) in zip(mt_gold, mt_gens):
                lp = wp3.has_oscillation_loop(ptxt, gids)
                ft.write(json.dumps({
                    "id": str(r["id"]), "en": r["source_en"], "target": r["ref1_dv"],
                    "prediction": ptxt, "loop": bool(lp),
                    "chrf_pp": round(wp3.compute_chrf_pp(ptxt, r["ref1_dv"]), 2),
                }, ensure_ascii=False) + "\n")
        with open(f"{pred_prefix}_{tag}_qa.jsonl", "w", encoding="utf-8") as fq:
            for r, (ptxt, gids) in zip(qa_gold, qa_gens):
                lp = wp3.has_oscillation_loop(ptxt, gids)
                fq.write(json.dumps({
                    "id": str(r["id"]), "question": r["question"], "target": r["ref1"],
                    "prediction": ptxt, "loop": bool(lp),
                    "dhivehi_norm_f1": round(wp3.compute_dhivehi_norm_f1(ptxt, r["ref1"]), 2),
                }, ensure_ascii=False) + "\n")

        mt_r1 = [r["ref1_dv"] for r in mt_gold]
        mt_r2 = [r["ref2_dv"] for r in mt_gold]
        qa_r1 = [r["ref1"] for r in qa_gold]
        qa_r2 = [r["ref2"] for r in qa_gold]
        res[tag] = {
            "mt": score_mt_full(mt_hyps, mt_r1, mt_r2),
            "qa": score_qa_full(qa_hyps, qa_r1, qa_r2),
            "tax_mt": score_taxonomy_split(mt_hyps, mt_r1),
            "tax_qa": score_taxonomy_split(qa_hyps, qa_r1),
            "tax_all": score_taxonomy_split(mt_hyps + qa_hyps, mt_r1 + qa_r1),
        }
    return res


# ==============================================================================
# SUB-TASK 1A: Complete Missing 54 Dual-Reference QA Items (Unify N=446 -> N=500)
# ==============================================================================
def run_subtask_1a(results: Dict[str, Any], device: torch.device) -> None:
    if results.get("subtask_1a_qa500_done"):
        print("[1A] Already complete, skipping.", flush=True)
        return
    print("=== SUB-TASK 1A: Completing missing 54 Dual-Ref QA items across saved checkpoints ===", flush=True)
    qa500 = load_jsonl(ROOT / "data/human_eval_v2/qa_dual_ref_500.jsonl")
    squad_by_id = {str(r["id"]): r for r in load_jsonl(ROOT / "data/v1_repo/context_qa/data/dhivehi_squad.jsonl")}

    targets = [
        ("gemma2b", GEMMA2B_PATH, "M0_SFT", ["protoA", "protoB"]),
        ("gemma2b", GEMMA2B_PATH, "M5_SFT", ["protoA", "protoB"]),
        ("gemma2b", GEMMA2B_PATH, "M6_SFT", ["protoA", "protoB"]),
        ("gemma2b", GEMMA2B_PATH, "M5_stage2", ["single"]),
        ("qwen3b", QWEN3B_PATH, "M0_SFT", ["protoA", "protoB"]),
        ("qwen3b", QWEN3B_PATH, "M2_SFT", ["protoA", "protoB"]),
        ("qwen3b", QWEN3B_PATH, "M5_SFT", ["protoA", "protoB"]),
        ("qwen3b", QWEN3B_PATH, "M5_stage2", ["single"]),
    ]

    summary_1a: Dict[str, Any] = {}
    for mtag, mpath, var, protos in targets:
        if not mpath:
            continue
        ckpt_dir = ROOT / "results/checkpoints" / (f"{mtag}_M5_stage2" if var == "M5_stage2" else f"sft_{mtag}_{var}")
        if not ckpt_dir.exists():
            print(f"[1A] Missing {ckpt_dir}, skipping.", flush=True)
            continue

        # Identify which of the 500 IDs are already predicted
        existing_maps: Dict[str, Dict[str, Dict[str, Any]]] = {}
        missing_rows_any: List[Dict[str, Any]] = []
        missing_ids_set: Set[str] = set()
        for pr in protos:
            if pr == "single":
                src_p = ROOT / f"results/predictions/{mtag}_M5_stage2_qa.jsonl"
            else:
                src_p = ROOT / f"results/predictions/sft_{mtag}_{var}_{pr}_qa.jsonl"
            rmap = {str(r["id"]): r for r in load_jsonl(src_p)} if src_p.exists() else {}
            existing_maps[pr] = rmap
            for r in qa500:
                rid = str(r["id"])
                if rid not in rmap and rid not in missing_ids_set:
                    missing_ids_set.add(rid)
                    missing_rows_any.append(r)

        if missing_rows_any:
            print(f"[1A] {mtag} {var}: generating {len(missing_rows_any)} missing QA items for {protos}", flush=True)
            model, _, htok, _ = load_any_checkpoint(mpath, mtag, var, use_4bit=(var != "M5_stage2"))
            prompts = []
            for r in missing_rows_any:
                sr = squad_by_id.get(str(r["id"]), r)
                ctx = (sr.get("context") or r.get("context") or "")[:450]
                q = sr.get("question") or r["question"]
                prompts.append(htok.format_chat(f"ލިޔުން: {ctx}\nސުވާލު: {q}"))

            for pr in protos:
                rep_p, ngr = (1.15, 3) if pr == "protoB" else (1.0, 0)
                gens = sft09.batched_greedy_generate_proto(
                    model, lambda s: htok.encode(s, max_len=384, append_eos=False), htok.decode,
                    htok.pad_id, htok.stop_ids, prompts, device, batch_size=32,
                    max_new_tokens=128, repetition_penalty=rep_p, no_repeat_ngram_size=ngr,
                )
                for r, (ptxt, gids) in zip(missing_rows_any, gens):
                    rid = str(r["id"])
                    if rid not in existing_maps[pr]:
                        existing_maps[pr][rid] = {
                            "id": rid,
                            "question": r["question"],
                            "target": r["ref1"],
                            "prediction": ptxt,
                            "loop": bool(wp3.has_oscillation_loop(ptxt, gids)),
                            "dhivehi_norm_f1": round(wp3.compute_dhivehi_norm_f1(ptxt, r["ref1"]), 2),
                        }
            del model
            torch.cuda.empty_cache()

        summary_1a[f"{mtag}_{var}"] = {}
        for pr in protos:
            out_name = f"dual500_{mtag}_{var}_{'protoA' if pr == 'single' else pr}_qa.jsonl"
            out_p = ROOT / "results/predictions" / out_name
            merged = []
            hyps, r1s, r2s = [], [], []
            for r in qa500:
                row = existing_maps[pr][str(r["id"])]
                merged.append(row)
                hyps.append(row["prediction"])
                r1s.append(r["ref1"])
                r2s.append(r["ref2"])
            out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in merged) + "\n", encoding="utf-8")
            sc = score_qa_full(hyps, r1s, r2s)
            tx = score_taxonomy_split(hyps, r1s)
            summary_1a[f"{mtag}_{var}"][pr] = {**sc, **tx}
            print(f"[1A] {mtag} {var} ({pr}, N={len(merged)}): DualNF1={sc['dual_max_normf1']:.2f} | Valid={tx['struct_valid_pct']:.2f}%", flush=True)

    results["subtask_1a_qa500"] = summary_1a
    results["subtask_1a_qa500_done"] = True
    save_progress(results)


# ==============================================================================
# SUB-TASK 1B: Legacy-Fili Logit Masking on Gemma-2-2B M5-SFT
# ==============================================================================
def run_subtask_1b(results: Dict[str, Any], device: torch.device) -> None:
    if results.get("subtask_1b_filimask_done"):
        print("[1B] Already complete, skipping.", flush=True)
        return
    print("=== SUB-TASK 1B: Gemma-2-2B M5-SFT with legacy isolated-fili logit masking ===", flush=True)
    model, base_tok, htok, orig_vocab = load_any_checkpoint(GEMMA2B_PATH, "gemma2b", "M5_SFT", use_4bit=True)
    legacy_fili_ids = set()
    for cp in range(0x07A6, 0x07B1):
        for tid in base_tok.encode(chr(cp), add_special_tokens=False):
            if 0 <= tid < orig_vocab:
                legacy_fili_ids.add(tid)
    # Also scan vocab for any 1-char token in U+07A6..U+07B0 inside base orig_vocab
    for tid in range(orig_vocab):
        try:
            dec = base_tok.decode([tid], skip_special_tokens=False)
            if len(dec) == 1 and 0x07A6 <= ord(dec) <= 0x07B0:
                legacy_fili_ids.add(tid)
        except Exception:
            pass
    ban_ids = sorted(legacy_fili_ids)
    print(f"[1B] Banning {len(ban_ids)} legacy isolated fili/sukun IDs in orig_vocab: {ban_ids}", flush=True)

    eval_res = eval_on_dual500_mt_qa(
        model, htok, device, ROOT / "results/predictions/sft_gemma2b_M5_SFT_filimask", batch_size=32, banned_logit_ids=ban_ids
    )
    results["subtask_1b_filimask"] = {"banned_token_ids": ban_ids, "eval": eval_res}
    results["subtask_1b_filimask_done"] = True
    print("[1B] Result:", json.dumps(results["subtask_1b_filimask"], indent=2), flush=True)
    del model
    torch.cuda.empty_cache()
    save_progress(results)


# ==============================================================================
# SUB-TASK 1C: Matched Constitutional Ref 1 vs. Offline Ref 2 (n=163) Min-20%
# ==============================================================================
def paired_bootstrap_p(diffs: List[float], n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
    rng = random.Random(seed)
    n = len(diffs)
    obs = sum(diffs) / n
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    boots.sort()
    ci = [round(boots[int(0.025 * n_boot)], 4), round(boots[min(n_boot - 1, int(0.975 * n_boot))], 4)]
    p_le = sum(1 for m in boots if m <= 0.0) / n_boot
    p_ge = sum(1 for m in boots if m >= 0.0) / n_boot
    p = min(1.0, max(1.0 / n_boot, 2.0 * min(p_le, p_ge)))
    return {"mean_diff": round(obs, 4), "ci_95": ci, "p_paired_boot": round(p, 4)}


def run_subtask_1c(results: Dict[str, Any], device: torch.device) -> None:
    if results.get("subtask_1c_const_mink_done"):
        print("[1C] Already complete, skipping.", flush=True)
        return
    print("=== SUB-TASK 1C: Constitutional Ref 1 vs. Ref 2 (n=163) Min-20% Audit ===", flush=True)
    trans_meta = load_jsonl(ROOT / "data/v1_repo/translation/translation.jsonl")
    legal_en = {r["translation"]["en"].strip() for r in trans_meta if (r.get("domain") or "").lower() == "legal"}
    mt_gold = load_jsonl(ROOT / "data/human_eval_v2/trans_dual_ref_500.jsonl")
    const_pairs = [r for r in mt_gold if r["source_en"].strip() in legal_en and r.get("ref2_dv", "").strip()]
    print(f"[1C] Loaded {len(const_pairs)} matched Constitutional Ref 1 vs. Ref 2 pairs.", flush=True)

    candidates = [
        ("Gemma-2-2B-It", GEMMA2B_PATH, False),
        ("Qwen2.5-3B-Instruct", QWEN3B_PATH, False),
        ("Llama-3.2-3B-Instruct", LLAMA3B_PATH, False),
        ("Gemma-2-9B-It", GEMMA9B_PATH, True),
        ("Qwen2.5-7B-Instruct", QWEN7B_PATH, True),
        ("Llama-3.1-8B-Instruct", LLAMA8B_PATH, True),
    ]

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    out_1c: Dict[str, Any] = {"n_pairs": len(const_pairs), "models": {}}
    for name, mpath, use_4bit in candidates:
        if not mpath:
            continue
        tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
        lkw: Dict[str, Any] = {"local_files_only": True, "device_map": "auto"}
        if "gemma-2" in mpath.lower():
            lkw["attn_implementation"] = "eager"
        if use_4bit:
            lkw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
            )
        else:
            lkw["torch_dtype"] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(mpath, **lkw)
        model.eval()

        s1, s2 = [], []
        for r in const_pairs:
            t1 = unicodedata.normalize("NFC", r["ref1_dv"].strip())
            t2 = unicodedata.normalize("NFC", r["ref2_dv"].strip())
            ids1 = tok(t1, return_tensors="pt", truncation=True, max_length=256).input_ids.to(model.device)
            ids2 = tok(t2, return_tensors="pt", truncation=True, max_length=256).input_ids.to(model.device)
            mk1, _ = mink02.compute_mink_score_for_text(model, ids1, 20.0)
            mk2, _ = mink02.compute_mink_score_for_text(model, ids2, 20.0)
            s1.append(mk1)
            s2.append(mk2)

        diffs = [a - b for a, b in zip(s1, s2)]
        mw_p = mink02.mann_whitney_p_value(s1, s2)
        pb = paired_bootstrap_p(diffs, n_boot=10000, seed=42)
        out_1c["models"][name] = {
            "ref1_min20_mean": round(float(np.mean(s1)), 4),
            "ref1_min20_std": round(float(np.std(s1)), 4),
            "ref2_min20_mean": round(float(np.mean(s2)), 4),
            "ref2_min20_std": round(float(np.std(s2)), 4),
            "delta_ref1_minus_ref2": round(float(np.mean(diffs)), 4),
            "mann_whitney_p": round(mw_p, 4),
            **pb,
        }
        print(f"[1C] {name}: Ref1={np.mean(s1):.4f} vs Ref2={np.mean(s2):.4f} | Delta={np.mean(diffs):+.4f} | p_boot={pb['p_paired_boot']:.4f} | p_mw={mw_p:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    results["subtask_1c_const_mink"] = out_1c
    results["subtask_1c_const_mink_done"] = True
    save_progress(results)


# ==============================================================================
# SUB-TASK 1D: Regime I Naive BPE Control on Qwen2.5-3B-Instruct (M6-SFT)
# ==============================================================================
def run_exact_mcq(model, base_tok, htok, device: torch.device, model_tag: str, variant: str) -> Dict[str, Any]:
    """Exact prompt & full-option log-prob scorer from 14_run_extended_ablations.py / 27_finish_qwen_eng_and_m6_mcq.py."""
    mcq_items = ext14.load_mcq_slice(500, 42)
    mcq_prompts = []
    for it in mcq_items:
        opts_str = "\n".join(it["options"])
        mcq_prompts.append(htok.format_chat(f"ސުވާލު: {it['question']}\n{opts_str}\nޖަވާބު (A/B/C/D):"))

    mcq_gens = sft09.batched_greedy_generate_proto(
        model, lambda s: htok.encode(s, max_len=384, append_eos=False), htok.decode,
        htok.pad_id, htok.stop_ids, mcq_prompts, device, batch_size=32, max_new_tokens=16,
        repetition_penalty=1.0, no_repeat_ngram_size=0,
    )

    gen_correct, lp_correct = 0, 0
    letters = ["A", "B", "C", "D"]
    out_p = ROOT / f"results/predictions/{model_tag}_{variant}_mcq.jsonl"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fm, torch.no_grad():
        for idx_m, (it, (ptxt, _)) in enumerate(zip(mcq_items, mcq_gens)):
            gold = str(it["answer"]).strip().upper()
            pred_gen = ext14.parse_mcq_choice(ptxt)
            if pred_gen == gold:
                gen_correct += 1

            p_ids = htok.encode(mcq_prompts[idx_m], max_len=384, append_eos=False)
            opt_scores = []
            for opt_txt in it["options"][:4]:
                o_ids = htok.encode(opt_txt, max_len=96, append_eos=False) or [htok.eos_id]
                full = torch.tensor([p_ids + o_ids], dtype=torch.long, device=device)
                out = model(input_ids=full, use_cache=False)
                logits = out.logits[0, len(p_ids) - 1 : len(p_ids) - 1 + len(o_ids), :].float()
                log_probs = F.log_softmax(logits, dim=-1)
                tgt = torch.tensor(o_ids, dtype=torch.long, device=device)
                tok_lps = log_probs.gather(1, tgt.unsqueeze(1)).squeeze(1)
                opt_scores.append(float(tok_lps.mean().item()))
            pred_lp = letters[int(np.argmax(opt_scores))]
            if pred_lp == gold:
                lp_correct += 1
            fm.write(json.dumps({
                "question": it["question"], "gold": gold,
                "pred_gen": pred_gen, "pred_logprob": pred_lp, "raw_gen": ptxt,
            }, ensure_ascii=False) + "\n")

    n_m = max(len(mcq_items), 1)
    return {
        "mcq_logprob_acc_pct": round(100.0 * lp_correct / n_m, 1),
        "mcq_gen_acc_pct": round(100.0 * gen_correct / n_m, 1),
    }


def run_exact_dven(model, htok, device: torch.device, model_tag: str, variant: str) -> Dict[str, Any]:
    """Exact DV->EN prompt & scorer matching 14_run_extended_ablations.py."""
    dven_items = ext14.load_dven_slice(500, 42)
    dven_prompts = [
        htok.format_chat(f"Translate the following Dhivehi text into English:\nDhivehi: {it['dv']}\nEnglish:")
        for it in dven_items
    ]
    dven_gens = sft09.batched_greedy_generate_proto(
        model, lambda s: htok.encode(s, max_len=384, append_eos=False), htok.decode,
        htok.pad_id, htok.stop_ids, dven_prompts, device, batch_size=32, max_new_tokens=128,
        repetition_penalty=1.0, no_repeat_ngram_size=0,
    )
    out_p = ROOT / f"results/predictions/{model_tag}_{variant}_dven.jsonl"
    hyps, refs, loops = [], [], 0
    with open(out_p, "w", encoding="utf-8") as fd:
        for it, (ptxt, gids) in zip(dven_items, dven_gens):
            lp = wp3.has_oscillation_loop(ptxt, gids)
            loops += int(lp)
            hyps.append(ptxt)
            refs.append(it["en"])
            fd.write(json.dumps({
                "id": it["id"], "dv": it["dv"], "target_en": it["en"], "prediction": ptxt, "loop": bool(lp)
            }, ensure_ascii=False) + "\n")
    return {
        "dv_en_chrf_pp": round(float(CHRF2.corpus_score(hyps, [refs]).score), 2),
        "dv_en_bleu": round(float(BLEU_METRIC.corpus_score(hyps, [refs]).score), 2),
        "dv_en_loop_pct": round(100.0 * loops / max(len(dven_items), 1), 1),
    }


def run_subtask_1d(results: Dict[str, Any], device: torch.device) -> None:
    if results.get("subtask_1d_qwen3b_m6_done"):
        print("[1D] Already complete, skipping.", flush=True)
        return
    print("=== SUB-TASK 1D: Qwen2.5-3B-Instruct M6-SFT (Naive Unconstrained BPE +8k + FOCUS + Stage 1 + SFT) ===", flush=True)
    corpus_path = ROOT / "data/processed/dhivehi_clean_pretrain.jsonl"
    sft_clean_path = ROOT / "data/processed/dhivehi_clean_sft_pairs.jsonl"
    tok_dir = ROOT / "results/tokenizers/naive_bpe_8192"
    naive_tok_path, pieces = m6_24.train_or_load_naive_bpe(corpus_path, tok_dir, vocab_size=8192)

    init_dir = ROOT / "results/checkpoints/qwen3b_init_naive_focus"
    init_pt = m6_24.run_focus_init_naive(
        QWEN3B_PATH, "qwen3b", naive_tok_path, pieces, corpus_path, sft_clean_path, init_dir, seed=42
    )
    s1_dir = ROOT / "results/checkpoints/qwen3b_M6_stage1"
    s1_pt = m6_24.run_stage1_naive(
        QWEN3B_PATH, "qwen3b", naive_tok_path, init_pt, corpus_path, sft_clean_path, s1_dir, stage1_steps=1500, seed=42
    )

    sft_dir = ROOT / "results/checkpoints/sft_qwen3b_M6_SFT"
    if not (sft_dir / "lora_adapters.pt").exists():
        # Reuse 24_run_m6_naive_bpe_control.py training + default evals (uses batch=32)
        rec = m6_24.run_sft_and_4task_eval_naive(
            QWEN3B_PATH, "qwen3b", naive_tok_path, init_pt, s1_pt, steps=1500, eval_batch_size=32, seed=42
        )
    else:
        rec = load_json_safe(sft_dir / "sft_metrics.json")

    # Re-load cleanly for exact Dual-Ref 500 MT/QA, exact DV->EN, exact MCQ, & English retention
    model, base_tok, htok, _ = load_any_checkpoint(QWEN3B_PATH, "qwen3b", "M6_SFT", use_4bit=True)
    eval_500 = eval_on_dual500_mt_qa(
        model, htok, device, ROOT / "results/predictions/dual500_qwen3b_M6_SFT", batch_size=32
    )
    # Also compute val NLL/BPB on 500 MT items
    mt_gold = load_jsonl(ROOT / "data/human_eval_v2/trans_dual_ref_500.jsonl")
    total_nll, total_tok, total_bytes = 0.0, 0, 0
    total_vocab = model.get_input_embeddings().weight.shape[0]
    with torch.no_grad():
        for r in mt_gold:
            dv = r["ref1_dv"]
            ids = htok.encode(dv, max_len=256, append_eos=True)
            if len(ids) < 3:
                continue
            t_ids = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=t_ids, use_cache=False)
            sl = out.logits[:, :-1, :].contiguous().float()
            lb = t_ids[:, 1:].contiguous()
            total_nll += float(F.cross_entropy(sl.view(-1, total_vocab), lb.view(-1), reduction="sum").item())
            total_tok += lb.numel()
            total_bytes += len(dv.encode("utf-8"))
    val_nll = round(total_nll / max(total_tok, 1), 4)
    val_bpb = round(total_nll / max(total_bytes * math.log(2.0), 1e-6), 3)

    dven_res = run_exact_dven(model, htok, device, "qwen3b", "M6_SFT")
    mcq_res = run_exact_mcq(model, base_tok, htok, device, "qwen3b", "M6_SFT")

    # English retention
    arc_items, hs_items = eng25.load_english_benchmarks(hellaswag_n=1000, seed=42)
    arc_res = eng25.score_choice_batch(model, base_tok, arc_items, device)
    hs_res = eng25.score_choice_batch(model, base_tok, hs_items, device)
    eng_rec = {
        "arc_challenge": arc_res,
        "hellaswag": hs_res,
        "arc_retention_pct": round(100.0 * arc_res["acc_norm"] / 48.21, 1),
        "hellaswag_retention_pct": round(100.0 * hs_res["acc_norm"] / 76.40, 1),
    }

    eng_json_p = ROOT / "results/english_retention_probe.json"
    eng_data = load_json_safe(eng_json_p)
    if "models" in eng_data and "qwen3b" in eng_data["models"]:
        eng_data["models"]["qwen3b"]["M6_SFT"] = eng_rec
        eng_json_p.write_text(json.dumps(eng_data, indent=2), encoding="utf-8")

    results["subtask_1d_qwen3b_m6"] = {
        "train_stats": {k: rec.get(k) for k in ("steps_completed", "initial_loss", "final_loss", "train_wall_sec", "sec_per_step", "mean_seq_tokens", "unmasked_embedding_rows", "total_vocab")},
        "val_nll": val_nll,
        "bits_per_byte": val_bpb,
        "dual500_eval": eval_500,
        "dven_eval": dven_res,
        "mcq_eval": mcq_res,
        "english_retention": eng_rec,
    }
    results["subtask_1d_qwen3b_m6_done"] = True
    print(f"[1D] Qwen3B M6-SFT DONE: BPB={val_bpb} | MT_A_Ref2={eval_500['protoA']['mt']['corpus_ref2_chrfpp']} | MT_B_Ref2={eval_500['protoB']['mt']['corpus_ref2_chrfpp']} | QA_A_Dual={eval_500['protoA']['qa']['dual_max_normf1']} | MCQ={mcq_res}", flush=True)
    del model
    torch.cuda.empty_cache()
    save_progress(results)


# ==============================================================================
# SUB-TASK 1E: Untruncated Qwen2.5-3B M0-SFT Diagnostic Control (Zero EOS Starvation)
# ==============================================================================
def utf8_safe_encode_response(base_tok, text: str, max_resp_toks: int, eos_id: int) -> Tuple[List[int], bool]:
    """
    Encode response under native byte-level tokenizer, preserving complete UTF-8 characters
    (never cutting mid-character across a 0xDE byte pair) and ALWAYS appending eos_id.
    """
    full_ids = base_tok.encode(text, add_special_tokens=False)
    reserve = max(1, max_resp_toks - 1)
    if len(full_ids) <= reserve:
        return full_ids + [eos_id], False
    # Trim prefix character-by-character from text until encoded length <= reserve
    trimmed = text
    lo, hi = 0, len(text)
    best_ids: List[int] = []
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = base_tok.encode(text[:mid], add_special_tokens=False)
        if len(cand) <= reserve:
            best_ids = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best_ids + [eos_id], True


def run_subtask_1e(results: Dict[str, Any], device: torch.device) -> None:
    if results.get("subtask_1e_m0_untrunc_done"):
        print("[1E] Already complete, skipping.", flush=True)
        return
    print("=== SUB-TASK 1E: Untruncated Qwen2.5-3B M0-SFT-Untrunc (max_len=1024, zero EOS starvation) ===", flush=True)

    wp3.set_deterministic_seed(42)
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base_tok = AutoTokenizer.from_pretrained(QWEN3B_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN3B_PATH,
        local_files_only=True,
        device_map="auto",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
        ),
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    orig_vocab = model.get_input_embeddings().weight.shape[0]
    htok = wp3.HybridGraftedTokenizer(
        base_tok, "M0", orig_vocab, [], ROOT / "results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json",
        is_llama=False, is_gemma=False,
    )
    sft_rows = load_jsonl(ROOT / "data/processed/dhivehi_adapt_mix.jsonl")

    out_dir = ROOT / "results/checkpoints/sft_qwen3b_M0_SFT_untrunc"
    out_dir.mkdir(parents=True, exist_ok=True)
    trunc_count = 0
    total_examples = 0

    if not (out_dir / "lora_adapters.pt").exists():
        for p in model.parameters():
            p.requires_grad = False
        in_mod = model.get_input_embeddings()
        out_mod = model.get_output_embeddings()
        in_mod.weight.data = in_mod.weight.data.to(torch.bfloat16)
        out_mod.weight.data = out_mod.weight.data.to(torch.bfloat16)
        out_mod.register_forward_pre_hook(lambda m, a: (a[0].to(out_mod.weight.dtype),) + a[1:])

        grad_mask = sft09.build_active_m0_grad_mask(base_tok, orig_vocab, sft_rows, in_mod.weight.device, is_gemma=False)
        in_emb = in_mod.weight
        in_emb.requires_grad = True
        in_emb.register_hook(lambda grad: grad * grad_mask.to(grad.device, dtype=grad.dtype))
        out_emb = out_mod.weight
        if out_emb is not in_emb:
            out_emb.requires_grad = True
            out_emb.register_hook(lambda grad: grad * grad_mask.to(grad.device, dtype=grad.dtype))

        target_mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        wp3.inject_lora_adapters(model, target_mods, r=16, alpha=32)

        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ("lora_" in n)]
        emb_params = [p for n, p in model.named_parameters() if p.requires_grad and ("lora_" not in n)]
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit([
            {"params": emb_params, "lr": 1.0e-4, "eps": 1.0e-6, "weight_decay": 0.01},
            {"params": lora_params, "lr": 2.0e-4, "eps": 1.0e-6, "weight_decay": 0.01},
        ])

        steps = 1500
        micro_bs, grad_accum = 2, 16  # identical effective batch=32, fits longer 1024-tok sequences safely in 24GB VRAM
        warmup_ratio = min(0.25, 100.0 / steps)
        total_tok_count, total_seq_count = 0, 0
        init_loss, final_loss = 0.0, 0.0
        t0 = time.time()
        model.train()
        sample_idx = 0

        for step in range(steps):
            lr_mult = wp3.get_lr_multiplier(step, steps, warmup_ratio=warmup_ratio)
            optimizer.param_groups[0]["lr"] = 1.0e-4 * lr_mult
            optimizer.param_groups[1]["lr"] = 2.0e-4 * lr_mult
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                b_ids, b_labels = [], []
                for _ in range(micro_bs):
                    row = sft_rows[sample_idx % len(sft_rows)]
                    sample_idx += 1
                    p_ids = htok.encode(htok.format_chat(row["prompt"]), max_len=512, append_eos=False)
                    r_budget = max(64, min(768, 1024 - len(p_ids)))
                    r_ids, was_tr = utf8_safe_encode_response(base_tok, row["response"], r_budget, htok.eos_id)
                    trunc_count += int(was_tr)
                    total_examples += 1
                    full = p_ids + r_ids
                    lbl = [-100] * len(p_ids) + r_ids
                    b_ids.append(full)
                    b_labels.append(lbl)
                    total_tok_count += len(full)
                    total_seq_count += 1
                max_l = max(len(x) for x in b_ids)
                t_in = torch.full((micro_bs, max_l), htok.pad_id, dtype=torch.long, device=device)
                t_lbl = torch.full((micro_bs, max_l), -100, dtype=torch.long, device=device)
                t_msk = torch.zeros((micro_bs, max_l), dtype=torch.long, device=device)
                for bi in range(micro_bs):
                    L = len(b_ids[bi])
                    t_in[bi, :L] = torch.tensor(b_ids[bi], dtype=torch.long, device=device)
                    t_lbl[bi, :L] = torch.tensor(b_labels[bi], dtype=torch.long, device=device)
                    t_msk[bi, :L] = 1
                out = model(input_ids=t_in, attention_mask=t_msk, use_cache=False)
                loss = F.cross_entropy(
                    out.logits[:, :-1, :].contiguous().float().view(-1, orig_vocab),
                    t_lbl[:, 1:].contiguous().view(-1),
                    ignore_index=-100,
                )
                (loss / grad_accum).backward()
                step_loss += float(loss.item()) / grad_accum
            torch.nn.utils.clip_grad_norm_(lora_params + emb_params, 1.0)
            optimizer.step()
            if step == 0:
                init_loss = step_loss
            final_loss = step_loss
            if (step + 1) % 250 == 0 or step == steps - 1:
                el = time.time() - t0
                print(f"[1E M0-Untrunc] Step {step+1}/{steps} loss={step_loss:.4f} | trunc={100.0*trunc_count/max(total_examples,1):.2f}% | {el/(step+1):.2f}s/step", flush=True)

        lora_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
        torch.save(lora_sd, out_dir / "lora_adapters.pt")
        torch.save(
            {
                "in_emb": in_mod.weight.detach().cpu(),
                "out_emb": out_mod.weight.detach().cpu(),
            },
            out_dir / "m0_emb.pt",
        )
        train_stats = {
            "steps_completed": steps,
            "initial_loss": round(init_loss, 4),
            "final_loss": round(final_loss, 4),
            "train_wall_sec": round(time.time() - t0, 1),
            "mean_seq_tokens": round(total_tok_count / max(total_seq_count, 1), 2),
            "utf8_char_truncated_pct": round(100.0 * trunc_count / max(total_examples, 1), 2),
            "eos_starved_pct": 0.0,
        }
        del optimizer
        torch.cuda.empty_cache()
    else:
        del model
        torch.cuda.empty_cache()
        model, base_tok, htok, orig_vocab = load_any_checkpoint(QWEN3B_PATH, "qwen3b", "M0_SFT_untrunc", use_4bit=True)
        train_stats = load_json_safe(out_dir / "sft_metrics.json").get("train_stats", {})

    model.eval()
    eval_500 = eval_on_dual500_mt_qa(
        model, htok, device, ROOT / "results/predictions/sft_qwen3b_M0_SFT_untrunc", batch_size=32
    )
    results["subtask_1e_m0_untrunc"] = {"train_stats": train_stats, "dual500_eval": eval_500}
    (out_dir / "sft_metrics.json").write_text(json.dumps(results["subtask_1e_m0_untrunc"], indent=2), encoding="utf-8")
    results["subtask_1e_m0_untrunc_done"] = True
    print(f"[1E] Qwen3B M0-Untrunc DONE: {json.dumps(eval_500['protoA'], indent=2)}", flush=True)
    del model
    torch.cuda.empty_cache()
    save_progress(results)


# ==============================================================================
# SUB-TASK 1F: De-Confounded Section 6 Mechanistic Probe (Word-Grouped & Last-Tok CKA/Recall + Active Pre-EOS S_t)
# ==============================================================================
def encode_with_word_spans(htok, text: str, max_len: int = 256) -> Tuple[List[int], List[Tuple[int, int]]]:
    """
    Tokenize whitespace words separately with their preceding space (matching BPE/SPM pre-tokenization)
    and return (token_ids, [(start_idx, end_idx), ...]) within the single full-sentence forward pass.
    """
    ids: List[int] = []
    spans: List[Tuple[int, int]] = []
    for m in re.finditer(r" ?\S+", text.strip()):
        piece = m.group(0)
        p_ids = htok.encode(piece, max_len=max_len, append_eos=False)
        if not p_ids:
            continue
        if len(ids) + len(p_ids) > max_len:
            break
        s = len(ids)
        ids.extend(p_ids)
        spans.append((s, len(ids)))
    if not ids:
        ids = htok.encode(text, max_len=max_len, append_eos=False)[:max_len]
        spans = [(0, len(ids))]
    return ids, spans


def pool_word_grouped(h_layer: torch.Tensor, spans: List[Tuple[int, int]]) -> np.ndarray:
    """h_layer: (T, D). Average within each word span first, then across words."""
    w_vecs = [h_layer[s:e].float().mean(dim=0) for s, e in spans if e > s]
    if not w_vecs:
        return h_layer.float().mean(dim=0).cpu().numpy()
    return torch.stack(w_vecs, dim=0).mean(dim=0).cpu().numpy()


def compute_retrieval_stats(dv_vecs: np.ndarray, en_vecs: np.ndarray) -> Dict[str, Any]:
    n = len(dv_vecs)
    Xn = dv_vecs / (np.linalg.norm(dv_vecs, axis=1, keepdims=True) + 1e-8)
    Yn = en_vecs / (np.linalg.norm(en_vecs, axis=1, keepdims=True) + 1e-8)
    sim = Xn @ Yn.T
    ranks = np.argsort(-sim, axis=1)
    r1_hits = [100.0 if i == ranks[i, 0] else 0.0 for i in range(n)]
    r5_hits = [100.0 if i in ranks[i, :5] else 0.0 for i in range(n)]
    cos_dv = Xn @ Xn.T
    aniso = (cos_dv.sum() - n) / max(n * (n - 1), 1)
    return {
        "cka": round(probe15.linear_cka(dv_vecs, en_vecs), 4),
        "recall1": round(float(np.mean(r1_hits)), 2),
        "recall5": round(float(np.mean(r5_hits)), 2),
        "anisotropy": round(float(aniso), 4),
        "r1_hits": r1_hits,
    }


def probe_model_deconfounded(
    base_model_path: str, model_tag: str, variant: str, par_200: List[Tuple[str, str]], device: torch.device
) -> Dict[str, Any]:
    use_4bit = variant != "M0"
    model, base_tok, htok, orig_vocab = load_any_checkpoint(
        base_model_path, model_tag, variant, use_4bit=use_4bit, need_attentions=True
    )
    total_vocab = model.get_input_embeddings().weight.shape[0]
    n_layers = model.config.num_hidden_layers
    byte_mask = probe15.build_incomplete_byte_mask(base_tok, total_vocab, orig_vocab, device)
    final_norm = model.model.norm
    lm_head = model.get_output_embeddings()

    ent_norm_curves = np.zeros(n_layers, dtype=np.float64)
    ent_raw_curves = np.zeros(n_layers, dtype=np.float64)
    ll_top1_curves = np.zeros(n_layers, dtype=np.float64)
    ll_byte_curves = np.zeros(n_layers, dtype=np.float64)

    dv_mean = [[] for _ in range(n_layers)]
    en_mean = [[] for _ in range(n_layers)]
    dv_word = [[] for _ in range(n_layers)]
    en_word = [[] for _ in range(n_layers)]
    dv_last = [[] for _ in range(n_layers)]
    en_last = [[] for _ in range(n_layers)]
    dv_lens, en_lens = [], []

    with torch.no_grad():
        for en_t, dv_t in par_200:
            dv_ids_list, dv_spans = encode_with_word_spans(htok, dv_t, max_len=256)
            dv_lens.append(len(dv_ids_list))
            dv_ids = torch.tensor([dv_ids_list], dtype=torch.long, device=device)
            out_dv = model(input_ids=dv_ids, output_attentions=True, output_hidden_states=True, use_cache=False)
            log_T = math.log(max(len(dv_ids_list), 2))
            for l in range(n_layers):
                att = out_dv.attentions[l][0].float().clamp(min=1e-12)
                raw_ent = float((-(att * att.log()).sum(dim=-1)).mean().item())
                ent_raw_curves[l] += raw_ent
                ent_norm_curves[l] += raw_ent / log_T

                h_l = out_dv.hidden_states[l + 1]
                logits_l = lm_head(final_norm(h_l))[0].float()
                probs_l = F.softmax(logits_l, dim=-1)
                top1_p, top1_id = probs_l.max(dim=-1)
                ll_top1_curves[l] += float(top1_p.mean().item())
                ll_byte_curves[l] += float(byte_mask[top1_id].float().mean().item())

                h0 = h_l[0]
                dv_mean[l].append(h0.float().mean(dim=0).cpu().numpy())
                dv_word[l].append(pool_word_grouped(h0, dv_spans))
                dv_last[l].append(h0[-1].float().cpu().numpy())

            en_ids_list, en_spans = encode_with_word_spans(htok, en_t, max_len=256)
            en_lens.append(len(en_ids_list))
            en_ids = torch.tensor([en_ids_list], dtype=torch.long, device=device)
            out_en = model(input_ids=en_ids, output_hidden_states=True, use_cache=False)
            for l in range(n_layers):
                h0_e = out_en.hidden_states[l + 1][0]
                en_mean[l].append(h0_e.float().mean(dim=0).cpu().numpy())
                en_word[l].append(pool_word_grouped(h0_e, en_spans))
                en_last[l].append(h0_e[-1].float().cpu().numpy())

    n_par = len(par_200)
    ent_norm_curves /= n_par
    ent_raw_curves /= n_par
    ll_top1_curves /= n_par
    ll_byte_curves = (ll_byte_curves / n_par) * 100.0

    # Layer-wise stats across all 3 pooling methods
    pooling_curves: Dict[str, Any] = {}
    for pname, dvs, ens in [("mean", dv_mean, en_mean), ("word", dv_word, en_word), ("last", dv_last, en_last)]:
        cka_c, r1_c, r5_c, ani_c = [], [], [], []
        best_l = -1
        best_r1 = -1.0
        best_hits = []
        for l in range(n_layers):
            st = compute_retrieval_stats(np.stack(dvs[l]), np.stack(ens[l]))
            cka_c.append(st["cka"])
            r1_c.append(st["recall1"])
            r5_c.append(st["recall5"])
            ani_c.append(st["anisotropy"])
            if st["recall1"] > best_r1:
                best_r1 = st["recall1"]
                best_l = l
                best_hits = st["r1_hits"]
        # Bootstrap 95% CI on peak Recall@1
        rng = random.Random(42)
        nh = len(best_hits)
        boots = sorted(sum(best_hits[rng.randrange(nh)] for _ in range(nh)) / nh for _ in range(10000))
        pooling_curves[pname] = {
            "cka_curve": cka_c,
            "peak_cka": round(max(cka_c), 4),
            "peak_cka_layer": int(np.argmax(cka_c)),
            "l0_anisotropy": ani_c[0],
            "final_anisotropy": ani_c[-1],
            "recall1_curve": r1_c,
            "peak_recall1": best_r1,
            "peak_recall1_layer": best_l,
            "peak_recall1_ci95": [round(boots[250], 2), round(boots[9750], 2)],
            "peak_recall5": max(r5_c),
        }

    # Pillar 4: Separate strictly active pre-EOS steps vs carried-forward state over N=100 prompts
    p4_prompts = [htok.format_chat(f"Translate English to Dhivehi: {en_t}") for en_t, _ in par_200[:100]]
    act_s_sum = np.zeros(128, dtype=np.float64)
    act_h_sum = np.zeros(128, dtype=np.float64)
    act_cnt = np.zeros(128, dtype=np.float64)
    car_s_sum = np.zeros(128, dtype=np.float64)
    car_h_sum = np.zeros(128, dtype=np.float64)
    terminated_total = 0

    with torch.no_grad():
        for start in range(0, 100, 20):
            bp = p4_prompts[start : start + 20]
            encs = [htok.encode(p, max_len=256, append_eos=False) for p in bp]
            ml = max(len(x) for x in encs)
            bs = len(encs)
            ci = torch.full((bs, ml), htok.pad_id, dtype=torch.long, device=device)
            cm = torch.zeros((bs, ml), dtype=torch.long, device=device)
            for bi, seq in enumerate(encs):
                ci[bi, ml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                cm[bi, ml - len(seq) :] = 1
            pkv = None
            finished = torch.zeros(bs, dtype=torch.bool, device=device)
            hist_h: List[torch.Tensor] = []
            last_s = torch.zeros(bs, dtype=torch.float32, device=device)
            last_ent = torch.zeros(bs, dtype=torch.float32, device=device)

            for t in range(128):
                if not finished.all():
                    out_g = model(input_ids=ci, attention_mask=cm, past_key_values=pkv, use_cache=True, output_hidden_states=True)
                    pkv = out_g.past_key_values
                    h_last = F.normalize(out_g.hidden_states[-1][:, -1, :].float(), p=2, dim=-1)
                    logits_t = out_g.logits[:, -1, :].float()
                    probs_t = F.softmax(logits_t, dim=-1).clamp(min=1e-12)
                    ent_t = -(probs_t * probs_t.log()).sum(dim=-1)
                    if hist_h:
                        prev_mat = torch.stack(hist_h[-16:], dim=1)
                        s_vals = torch.bmm(prev_mat, h_last.unsqueeze(-1)).squeeze(-1).max(dim=1).values
                    else:
                        s_vals = torch.zeros(bs, dtype=torch.float32, device=device)
                    active = ~finished
                    act_s_sum[t] += float(s_vals[active].sum().item())
                    act_h_sum[t] += float(ent_t[active].sum().item())
                    act_cnt[t] += float(active.sum().item())

                    last_s = torch.where(active, s_vals, torch.ones_like(last_s))
                    last_ent = torch.where(active, ent_t, torch.zeros_like(last_ent))
                    hist_h.append(h_last)
                    if len(hist_h) > 16:
                        hist_h.pop(0)
                    nxt = torch.argmax(logits_t, dim=-1)
                    for bi in range(bs):
                        if not finished[bi] and int(nxt[bi].item()) in htok.stop_ids:
                            finished[bi] = True
                    ci = nxt.unsqueeze(-1)
                    cm = torch.cat([cm, (~finished).long().unsqueeze(-1)], dim=1)
                else:
                    last_s = torch.ones(bs, dtype=torch.float32, device=device)
                    last_ent = torch.zeros(bs, dtype=torch.float32, device=device)
                car_s_sum[t] += float(last_s.sum().item())
                car_h_sum[t] += float(last_ent.sum().item())
            terminated_total += int(finished.sum().item())
            del pkv, hist_h
            torch.cuda.empty_cache()

    late_slice = slice(24, n_layers) if n_layers >= 32 else slice(18, n_layers)
    del model
    torch.cuda.empty_cache()

    return {
        "n_layers": n_layers,
        "mean_dv_tok_len": round(float(np.mean(dv_lens)), 1),
        "mean_en_tok_len": round(float(np.mean(en_lens)), 1),
        "pillar1_l8_13_norm_ent": round(float(np.mean(ent_norm_curves[8:14])), 4),
        "pillar1_late_norm_ent": round(float(np.mean(ent_norm_curves[late_slice])), 4),
        "pillar1_l8_13_raw_ent": round(float(np.mean(ent_raw_curves[8:14])), 4),
        "pillar2_final_top1_prob": round(float(ll_top1_curves[-1]), 4),
        "pillar2_final_byte_frag_pct": round(float(ll_byte_curves[-1]), 2),
        "pillar3_pooling": pooling_curves,
        "pillar4": {
            "active_pre_eos_S64": round(float(act_s_sum[63] / max(act_cnt[63], 1.0)), 4),
            "active_pre_eos_S128": round(float(act_s_sum[127] / max(act_cnt[127], 1.0)), 4),
            "active_pre_eos_n128": int(act_cnt[127]),
            "active_pre_eos_H128": round(float(act_h_sum[127] / max(act_cnt[127], 1.0)), 4),
            "carried_forward_S128": round(float(car_s_sum[127] / 100.0), 4),
            "eos_terminated_by_128_pct": round(float(terminated_total), 1),
        },
    }


def run_subtask_1f(results: Dict[str, Any], device: torch.device) -> None:
    if results.get("subtask_1f_deconf_probe_done"):
        print("[1F] Already complete, skipping.", flush=True)
        return
    print("=== SUB-TASK 1F: De-Confounded Section 6 Mechanistic Probe ===", flush=True)
    par_200 = probe15.load_parallel_200(42)
    targets = [
        ("qwen3b", QWEN3B_PATH, ["M0", "M0_SFT", "M0_SFT_untrunc", "M2_SFT", "M5_stage2", "M6_SFT", "M5_SFT"]),
        ("gemma2b", GEMMA2B_PATH, ["M0", "M0_SFT", "M6_SFT", "M5_SFT"]),
    ]
    out_1f = results.get("subtask_1f_deconf_probe", {})
    for mtag, mpath, vars_list in targets:
        if not mpath:
            continue
        out_1f.setdefault(mtag, {})
        for var in vars_list:
            if var in out_1f[mtag]:
                print(f"[1F] Reusing {mtag} {var}", flush=True)
                continue
            print(f"[1F] Probing {mtag} {var}...", flush=True)
            out_1f[mtag][var] = probe_model_deconfounded(mpath, mtag, var, par_200, device)
            p3w = out_1f[mtag][var]["pillar3_pooling"]["word"]
            p3m = out_1f[mtag][var]["pillar3_pooling"]["mean"]
            p4 = out_1f[mtag][var]["pillar4"]
            print(
                f"[1F] {mtag} {var}: len={out_1f[mtag][var]['mean_dv_tok_len']} | "
                f"word(Aniso0={p3w['l0_anisotropy']}, CKA={p3w['peak_cka']}@L{p3w['peak_cka_layer']}, R@1={p3w['peak_recall1']}% {p3w['peak_recall1_ci95']}) | "
                f"mean(Aniso0={p3m['l0_anisotropy']}, R@1={p3m['peak_recall1']}%) | "
                f"P4(EOS={p4['eos_terminated_by_128_pct']}%, active_S128={p4['active_pre_eos_S128']} n={p4['active_pre_eos_n128']})",
                flush=True,
            )
            results["subtask_1f_deconf_probe"] = out_1f
            save_progress(results)

    results["subtask_1f_deconf_probe_done"] = True
    save_progress(results)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Round3-GPU] Started on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)
    print(f"[Models] GEMMA2B={GEMMA2B_PATH}\n         QWEN3B={QWEN3B_PATH}\n         LLAMA3B={LLAMA3B_PATH}", flush=True)

    results = load_json_safe(OUT_JSON)

    # Fast (~10 min total) high-value empirical checks first
    run_subtask_1a(results, device)
    run_subtask_1b(results, device)
    run_subtask_1c(results, device)

    # Full training controls (~2.5 hr total)
    run_subtask_1d(results, device)
    run_subtask_1e(results, device)

    # De-confounded probing (~10 min total) covering M6_SFT and M0_SFT_untrunc too
    run_subtask_1f(results, device)

    results["total_wall_sec"] = round(time.time() - t0, 1)
    save_progress(results)
    print(f"ROUND3_GPU_ALL_DONE in {results['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()

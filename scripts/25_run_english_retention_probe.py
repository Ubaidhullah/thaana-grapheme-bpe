#!/usr/bin/env python3
"""
Phase 2: General-Domain English Retention Probe (0-shot, deterministic length-normalized log-likelihood).
Evaluates M0 (Vanilla Base), M0-SFT, M5-SFT, and M6-SFT on:
  - ARC-Challenge (full test set: 1,172 items)
  - HellaSwag (validation split, fixed-seed 1,000-item slice, seed=42)
Saves exact accuracies and relative retention (% of M0 base) to results/english_retention_probe.json.
"""
import argparse
import importlib.util
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).parent
_SPEC06 = importlib.util.spec_from_file_location("wp3_06", str(SCRIPTS_DIR / "06_train_stage1_stage2.py"))
wp3 = importlib.util.module_from_spec(_SPEC06)
_SPEC06.loader.exec_module(wp3)


def load_english_benchmarks(hellaswag_n: int = 1000, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    from datasets import load_dataset

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = []
    for row in arc_ds:
        q = row["question"].strip()
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        gold = labels.index(row["answerKey"])
        arc_items.append({
            "prompt": f"Question: {q}\nAnswer:",
            "choices": [f" {t.strip()}" for t in texts],
            "gold": gold,
        })

    hs_ds = load_dataset("Rowan/hellaswag", split="validation")
    idxs = list(range(len(hs_ds)))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    hs_items = []
    for i in idxs[:hellaswag_n]:
        row = hs_ds[i]
        ctx = f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}".strip()
        hs_items.append({
            "prompt": ctx,
            "choices": [f" {e.strip()}" for e in row["endings"]],
            "gold": int(row["label"]),
        })
    return arc_items, hs_items


def score_choice_batch(model, base_tok, items: List[Dict], device: torch.device) -> Dict[str, float]:
    """Standard lm-eval length-normalized log-likelihood accuracy (acc_norm) and raw acc."""
    model.eval()
    correct_raw = 0
    correct_norm = 0
    with torch.no_grad():
        for idx, it in enumerate(items):
            p_ids = base_tok.encode(it["prompt"], add_special_tokens=True)
            best_raw, best_norm = -1e18, -1e18
            pred_raw, pred_norm = 0, 0
            for ci, ch in enumerate(it["choices"]):
                c_ids = base_tok.encode(ch, add_special_tokens=False)
                if not c_ids:
                    continue
                full = (p_ids + c_ids)[-512:]
                c_len = min(len(c_ids), len(full) - 1)
                t_in = torch.tensor([full], dtype=torch.long, device=device)
                out = model(input_ids=t_in, use_cache=False)
                logits = out.logits[0, -(c_len + 1) : -1, :].float()
                targets = t_in[0, -c_len:]
                lp = F.log_softmax(logits, dim=-1)
                tok_lps = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                raw_sum = float(tok_lps.sum().item())
                char_norm = raw_sum / max(len(ch.strip()), 1)
                if raw_sum > best_raw:
                    best_raw, pred_raw = raw_sum, ci
                if char_norm > best_norm:
                    best_norm, pred_norm = char_norm, ci
            if pred_raw == it["gold"]:
                correct_raw += 1
            if pred_norm == it["gold"]:
                correct_norm += 1
    n = max(len(items), 1)
    return {
        "n": len(items),
        "acc": round(100.0 * correct_raw / n, 2),
        "acc_norm": round(100.0 * correct_norm / n, 2),
    }


def load_checkpoint_model(base_model_path: str, model_tag: str, variant: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    is_gemma = "gemma" in model_tag.lower() or "gemma" in base_model_path.lower()
    base_tok = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
    load_kw: Dict[str, Any] = {"local_files_only": True, "device_map": "auto"}
    if is_gemma:
        load_kw["attn_implementation"] = "eager"
    if variant == "M0":
        load_kw["torch_dtype"] = torch.bfloat16
    else:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kw)
    orig_vocab, hidden_dim = model.get_input_embeddings().weight.shape

    if variant in ("M5_SFT", "M6_SFT"):
        ckpt_dir = Path("results/checkpoints") / f"sft_{model_tag}_{variant}"
        emb_ckpt = torch.load(ckpt_dir / "grafted_sft.pt", map_location="cpu")
        num_new = emb_ckpt["in_emb"].shape[0]
        orig_in = model.get_input_embeddings().weight.data.clone()
        orig_out = model.get_output_embeddings().weight.data.clone()
        if is_gemma and getattr(model.config, "tie_word_embeddings", True):
            model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
            with torch.no_grad():
                model.get_input_embeddings().weight.data[:orig_vocab] = orig_in
                model.get_input_embeddings().weight.data[orig_vocab:] = emb_ckpt["in_emb"].to(orig_in.device, dtype=orig_in.dtype)
            model.tie_weights()
        else:
            model.config.tie_word_embeddings = False
            model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
            new_lm = torch.nn.Linear(hidden_dim, orig_vocab + num_new, bias=False, device=orig_out.device, dtype=orig_out.dtype)
            with torch.no_grad():
                model.get_input_embeddings().weight.data[:orig_vocab] = orig_in
                model.get_input_embeddings().weight.data[orig_vocab:] = emb_ckpt["in_emb"].to(orig_in.device, dtype=orig_in.dtype)
                new_lm.weight.data[:orig_vocab] = orig_out
                new_lm.weight.data[orig_vocab:] = emb_ckpt["out_emb"].to(orig_out.device, dtype=orig_out.dtype)
            model.set_output_embeddings(new_lm)

    if variant in ("M0_SFT", "M5_SFT", "M6_SFT"):
        ckpt_dir = Path("results/checkpoints") / f"sft_{model_tag}_{variant}"
        wp3.inject_lora_adapters(model, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], r=16, alpha=32)
        lora_sd = torch.load(ckpt_dir / "lora_adapters.pt", map_location=model.device)
        model.load_state_dict(lora_sd, strict=False)

    model.eval()
    return model, base_tok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gemma2b-path", type=str, required=True)
    parser.add_argument("--qwen3b-path", type=str, required=True)
    parser.add_argument("--hellaswag-n", type=int, default=1000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arc_items, hs_items = load_english_benchmarks(hellaswag_n=args.hellaswag_n, seed=42)
    print(f"[EngProbe] Loaded ARC-Challenge ({len(arc_items)}) and HellaSwag ({len(hs_items)})", flush=True)

    plan = [
        ("gemma2b", args.gemma2b_path, ["M0", "M0_SFT", "M5_SFT", "M6_SFT"]),
        ("qwen3b", args.qwen3b_path, ["M0", "M0_SFT", "M5_SFT", "M6_SFT"]),
    ]
    results: Dict[str, Any] = {"arc_n": len(arc_items), "hellaswag_n": len(hs_items), "models": {}}

    for mtag, mpath, variants in plan:
        results["models"][mtag] = {}
        base_arc = None
        base_hs = None
        for var in variants:
            if var != "M0" and not (Path("results/checkpoints") / f"sft_{mtag}_{var}" / "lora_adapters.pt").exists():
                print(f"[EngProbe] Skipping {mtag} {var} (checkpoint not found)", flush=True)
                continue
            t0 = time.time()
            model, tok = load_checkpoint_model(mpath, mtag, var)
            arc_res = score_choice_batch(model, tok, arc_items, device)
            hs_res = score_choice_batch(model, tok, hs_items, device)
            if var == "M0":
                base_arc = arc_res["acc_norm"]
                base_hs = hs_res["acc_norm"]
            rec = {
                "arc_challenge": arc_res,
                "hellaswag": hs_res,
                "arc_retention_pct": round(100.0 * arc_res["acc_norm"] / max(base_arc or 1.0, 1e-6), 1),
                "hellaswag_retention_pct": round(100.0 * hs_res["acc_norm"] / max(base_hs or 1.0, 1e-6), 1),
                "elapsed_sec": round(time.time() - t0, 1),
            }
            results["models"][mtag][var] = rec
            print(f"[EngProbe] {mtag} {var}: ARC={arc_res['acc_norm']:.2f}% ({rec['arc_retention_pct']}% ret) | HS={hs_res['acc_norm']:.2f}% ({rec['hellaswag_retention_pct']}% ret) [{rec['elapsed_sec']}s]", flush=True)
            del model
            torch.cuda.empty_cache()

    out_path = Path("results/english_retention_probe.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[EngProbe] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

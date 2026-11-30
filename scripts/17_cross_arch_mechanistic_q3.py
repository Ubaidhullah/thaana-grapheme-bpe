#!/usr/bin/env python3
"""
Q3 Cross-Architecture Mechanistic Replication (Llama-3.1-8B-Instruct preferred, 4-bit NF4).

Probes Pillar 1 (Stride-3 periodic attention mass M3 & normalized Shannon attention entropy H_tilde
across early/mid/late layers) and Pillar 2 (Logit-lens final-layer & peak-layer Incomplete UTF-8
Byte-Fragment % and top-1 probability) across:
  - Condition A: Vanilla base model (M0, UTF-8 byte fallback)
  - Condition B: Identical base model on Romanized Male Latin (M0-Latin)
  - Condition C: Grafted Thaana-GraphemeBPE + FOCUS Stage-2 checkpoint (M5_stage2)

Saves results to results/q3_cross_arch_mechanistic.json and prints a side-by-side comparison table
against Qwen2.5-3B (M0 vs. M5_stage2).
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "results/q3_cross_arch_mechanistic.json"

THAANA_TO_LATIN = {
    "ހ": "h", "ށ": "sh", "ނ": "n", "ރ": "r", "ބ": "b", "ޅ": "lh", "ކ": "k", "އ": "",
    "ވ": "v", "މ": "m", "ފ": "f", "ދ": "dh", "ތ": "th", "ލ": "l", "ގ": "g", "ޏ": "gn",
    "ސ": "s", "ޑ": "d", "ޒ": "z", "ޓ": "t", "ޔ": "y", "ޕ": "p", "ޖ": "j", "ޗ": "ch",
    "ަ": "a", "ާ": "aa", "ި": "i", "ީ": "ee", "ު": "u", "ޫ": "oo", "ެ": "e", "ޭ": "ey",
    "ޮ": "o", "ޯ": "oa", "ް": "",
}


def transliterate_thaana_to_latin(text: str) -> str:
    return "".join(THAANA_TO_LATIN.get(ch, ch) for ch in text)


def load_wp3_module():
    spec = importlib.util.spec_from_file_location("wp3_06", str(ROOT / "scripts/06_train_stage1_stage2.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def detect_cached_model() -> Tuple[str, str, Path, Path, bool]:
    """Return (display_name, tag, base_path, stage2_dir, is_llama)."""
    candidates = [
        (
            "Llama-3.1-8B-Instruct",
            "llama8b",
            Path("/root/autodl-fs/models/models/LLM-Research--Meta-Llama-3.1-8B-Instruct/snapshots/master"),
            ROOT / "results/checkpoints/llama8b_M5_stage2",
            True,
        ),
        (
            "Qwen2.5-7B-Instruct",
            "qwen7b",
            Path("/root/autodl-fs/models/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master"),
            ROOT / "results/checkpoints/qwen7b_M5_stage2",
            False,
        ),
    ]
    for name, tag, base_p, s2_p, is_llama in candidates:
        if base_p.exists() and (s2_p / "grafted_stage2.pt").exists():
            return name, tag, base_p, s2_p, is_llama
    raise FileNotFoundError("No cached Llama-3.1-8B-Instruct or Qwen2.5-7B-Instruct base + M5_stage2 checkpoint found.")


def build_incomplete_byte_mask(base_tok: Any, total_vocab: int, orig_vocab: int, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(total_vocab, dtype=torch.bool, device=device)
    for tid in range(orig_vocab):
        try:
            s = base_tok.decode([tid], skip_special_tokens=False)
            if "\ufffd" in s:
                mask[tid] = True
        except Exception:
            mask[tid] = True
    return mask


def load_parallel_sentences(n_samples: int = 150, seed: int = 42) -> List[Tuple[str, str]]:
    """Exact same seed=42 parallel split as scripts/15_deep_mechanistic_probing.py."""
    rows = [json.loads(l) for l in open(ROOT / "data/v1_repo/translation/translation.jsonl", "r", encoding="utf-8") if l.strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    return [(r["translation"]["en"].strip(), r["translation"]["dv"].strip()) for r in rows[:n_samples]]


def probe_condition(
    model: Any,
    encode_fn,
    texts: List[str],
    byte_mask: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    n_layers = model.config.num_hidden_layers
    final_norm = model.model.norm
    lm_head = model.get_output_embeddings()

    ent_curve = np.zeros(n_layers, dtype=np.float64)
    mod3_curve = np.zeros(n_layers, dtype=np.float64)
    ll_top1_curve = np.zeros(n_layers, dtype=np.float64)
    ll_byte_curve = np.zeros(n_layers, dtype=np.float64)
    seq_lens: List[int] = []

    with torch.no_grad():
        for txt in texts:
            ids_list = encode_fn(txt)
            if len(ids_list) < 4:
                continue
            input_ids = torch.tensor([ids_list], dtype=torch.long, device=device)
            T = input_ids.shape[1]
            seq_lens.append(T)

            out = model(input_ids=input_ids, output_attentions=True, output_hidden_states=True, use_cache=False)

            idx = torch.arange(T, device=device)
            delta_t = idx.unsqueeze(1) - idx.unsqueeze(0)
            mod3_mask = ((delta_t > 0) & ((delta_t % 3) == 0)).float()
            t_start = max(4, T // 2)
            log_t = torch.log(torch.arange(1, T + 1, dtype=torch.float32, device=device).clamp(min=2.0))

            for l in range(n_layers):
                att = out.attentions[l][0].float()  # (H, T, T)
                att_c = att.clamp(min=1e-12)
                ent = -(att * att_c.log()).sum(dim=-1)  # (H, T)
                norm_ent = ent[:, t_start:] / log_t[t_start:].unsqueeze(0)
                ent_curve[l] += float(norm_ent.mean().item())

                m3 = (att[:, t_start:, :] * mod3_mask[t_start:, :].unsqueeze(0)).sum(dim=-1)
                mod3_curve[l] += float(m3.mean().item())

                h_l = out.hidden_states[l + 1]  # (1, T, D)
                logits_l = lm_head(final_norm(h_l))[0].float()
                probs_l = F.softmax(logits_l, dim=-1)
                top1_p, top1_id = probs_l.max(dim=-1)
                ll_top1_curve[l] += float(top1_p.mean().item())
                ll_byte_curve[l] += float(byte_mask[top1_id].float().mean().item())

    n_used = max(len(seq_lens), 1)
    ent_curve /= n_used
    mod3_curve /= n_used
    ll_top1_curve /= n_used
    ll_byte_curve = (ll_byte_curve / n_used) * 100.0

    # Layer bands (scaled cleanly to any n_layers, e.g. 32 for Llama-3.1-8B)
    b1 = n_layers // 3
    b2 = (2 * n_layers) // 3
    peak_byte_layer = int(np.argmax(ll_byte_curve))

    return {
        "n_sequences": n_used,
        "mean_seq_len": round(float(np.mean(seq_lens)), 1),
        "n_layers": n_layers,
        "overall_mod3_mass": round(float(mod3_curve.mean()), 4),
        "overall_norm_entropy": round(float(ent_curve.mean()), 4),
        "early_layers_entropy": round(float(ent_curve[:b1].mean()), 4),
        "mid_layers_entropy": round(float(ent_curve[b1:b2].mean()), 4),
        "late_layers_entropy": round(float(ent_curve[b2:].mean()), 4),
        "layers_8_13_entropy": round(float(ent_curve[8:14].mean()), 4),
        "final_layer_idx": n_layers - 1,
        "final_layer_byte_frag_pct": round(float(ll_byte_curve[-1]), 2),
        "final_layer_top1_prob": round(float(ll_top1_curve[-1]), 4),
        "peak_byte_frag_layer": peak_byte_layer,
        "peak_byte_frag_pct": round(float(ll_byte_curve[peak_byte_layer]), 2),
        "layer_entropy_curve": [round(float(x), 4) for x in ent_curve],
        "layer_mod3_curve": [round(float(x), 4) for x in mod3_curve],
        "layer_ll_top1_curve": [round(float(x), 4) for x in ll_top1_curve],
        "layer_ll_byte_frag_curve": [round(float(x), 2) for x in ll_byte_curve],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=150)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.time()
    wp3 = load_wp3_module()
    model_name, tag, base_path, s2_dir, is_llama = detect_cached_model()
    print(f"Selected cross-architecture model: {model_name} (tag={tag}, base={base_path}, s2={s2_dir})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = load_parallel_sentences(n_samples=args.n_samples, seed=42)
    dv_texts = [dv for _, dv in pairs]
    latin_texts = [transliterate_thaana_to_latin(dv) for dv in dv_texts]

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # ---- 1. Load Vanilla Base Model (M0, 4-bit NF4, eager attention) ----
    base_tok = AutoTokenizer.from_pretrained(str(base_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(base_path),
        quantization_config=bnb_cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="auto",
        local_files_only=True,
    )
    model.eval()
    orig_vocab, hidden_dim = model.get_input_embeddings().weight.shape
    byte_mask_m0 = build_incomplete_byte_mask(base_tok, orig_vocab, orig_vocab, device)

    enc_m0 = lambda s: base_tok.encode(s, add_special_tokens=False)[:192]

    print(f"Probing Condition A ({model_name} M0, UTF-8 byte fallback, N={len(dv_texts)})...")
    res_m0 = probe_condition(model, enc_m0, dv_texts, byte_mask_m0, device)

    print(f"Probing Condition B ({model_name} M0-Latin, Romanized Male Latin, N={len(latin_texts)})...")
    res_latin = probe_condition(model, enc_m0, latin_texts, byte_mask_m0, device)

    # ---- 2. Graft M5_stage2 (Thaana-GraphemeBPE + FOCUS + Stage-2 LoRA) onto same 4-bit base ----
    print(f"Loading grafted M5_stage2 checkpoint from {s2_dir}...")
    init_ckpt = torch.load(ROOT / f"results/checkpoints/{tag}_init_focus_tokalign/grafted_embeddings.pt", map_location="cpu")
    pieces = init_ckpt["pieces"]
    num_new = len(pieces)
    emb_ckpt = torch.load(s2_dir / "grafted_stage2.pt", map_location="cpu")

    orig_in = model.get_input_embeddings().weight.data.clone()
    orig_out = model.get_output_embeddings().weight.data.clone()
    model.config.tie_word_embeddings = False
    model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
    new_lm_head = nn.Linear(hidden_dim, orig_vocab + num_new, bias=False, device=orig_out.device, dtype=torch.bfloat16)
    with torch.no_grad():
        model.get_input_embeddings().weight.data[:orig_vocab] = orig_in
        model.get_input_embeddings().weight.data[orig_vocab:] = emb_ckpt["in_emb"].to(orig_in.device, dtype=orig_in.dtype)
        new_lm_head.weight.data[:orig_vocab] = orig_out.to(torch.bfloat16)
        new_lm_head.weight.data[orig_vocab:] = emb_ckpt["out_emb"].to(orig_out.device, dtype=torch.bfloat16)
    model.set_output_embeddings(new_lm_head)

    lora_file = s2_dir / "lora_adapters.pt"
    if lora_file.exists():
        wp3.inject_lora_adapters(model, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], r=16, alpha=32)
        model.load_state_dict(torch.load(lora_file, map_location=device), strict=False)
    model.eval()

    morph_tok_path = ROOT / "results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json"
    htok = wp3.HybridGraftedTokenizer(base_tok, "M5", orig_vocab, pieces, morph_tok_path, is_llama=is_llama, is_gemma=False)
    byte_mask_m5 = build_incomplete_byte_mask(base_tok, orig_vocab + num_new, orig_vocab, device)
    enc_m5 = lambda s: htok.encode(s, max_len=192, append_eos=False)

    print(f"Probing Condition C ({model_name} M5_stage2, Thaana-GraphemeBPE + FOCUS, N={len(dv_texts)})...")
    res_m5 = probe_condition(model, enc_m5, dv_texts, byte_mask_m5, device)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "model_name": model_name,
        "model_tag": tag,
        "quantization": "4-bit NF4 (compute bfloat16)",
        "n_samples": args.n_samples,
        "elapsed_sec": round(time.time() - t0, 1),
        "conditions": {
            "M0_UTF8": res_m0,
            "M0_Latin": res_latin,
            "M5_stage2": res_m5,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact comparison table alongside Qwen2.5-3B (reference from paper Table tab:mechanistic_4pillar)
    print("\n" + "=" * 108)
    print(f"Q3 CROSS-ARCHITECTURE MECHANISTIC REPLICATION ({model_name}, 4-bit NF4, N={args.n_samples})")
    print("=" * 108)
    print(f"{'Model / Condition':<36} | {'MeanT':>5} | {'Mod-3 M3':>8} | {'H_tilde':>7} | {'L8-13 H':>7} | {'Final Byte%':>11} | {'Peak Byte% (L)':>14} | {'Final Top1':>10}")
    print("-" * 108)
    for cname, r in out["conditions"].items():
        print(
            f"{model_name + ' ' + cname:<36} | {r['mean_seq_len']:>5.1f} | {r['overall_mod3_mass']:>8.4f} | "
            f"{r['overall_norm_entropy']:>7.4f} | {r['layers_8_13_entropy']:>7.4f} | "
            f"{r['final_layer_byte_frag_pct']:>10.2f}% | {r['peak_byte_frag_pct']:>8.2f}% (L{r['peak_byte_frag_layer']:<2}) | "
            f"{r['final_layer_top1_prob']:>10.4f}"
        )
    print("-" * 108)
    print(f"{'Qwen2.5-3B M0 (WP2 Ref, N=200)':<36} | {'---':>5} | {'0.2942':>8} | {'0.4394':>7} | {'0.2298':>7} | {'69.35%':>11} | {'85.06% (L34)':>14} | {'0.5865':>10}")
    print(f"{'Qwen2.5-3B M0-Latin (WP2 Ref, N=200)':<36} | {'---':>5} | {'0.2878':>8} | {'0.4905':>7} | {'---':>7} | {'---':>11} | {'---':>14} | {'---':>10}")
    print(f"{'Qwen2.5-3B M5_stage2 (WP2 Ref)':<36} | {'---':>5} | {'0.2733':>8} | {'0.4773':>7} | {'0.2364':>7} | {'0.04%':>11} | {'---':>14} | {'0.1805':>10}")
    print(f"\nSaved results to {OUT_PATH} in {out['elapsed_sec']}s.")


if __name__ == "__main__":
    main()

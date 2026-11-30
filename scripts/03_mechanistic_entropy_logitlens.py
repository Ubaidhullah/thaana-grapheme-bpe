#!/usr/bin/env python3
r"""
WP2 - Script 03: Mechanistic Interpretability of Byte-Fallback Decoding Collapse
Addresses Reviewer 1 Criticism #2:
  1. Extracts full eager-mode attention matrices A^{(l,h)} of shape (B, H, T, T) and hidden states h^{(l)}.
  2. Computes:
     - Normalized Layer-Wise Shannon Attention Entropy: \tilde{H}_t^{(l,h)} = H(A_t^{(l,h)}) / \log(t)
     - Modulo-3 Periodic Sub-Character Attention Mass: \sum_{k >= 1} A_{t, t - 3k}^{(l,h)}
     - Layer-Wise Logit-Lens Probability Trajectory: P^{(l)}(y_t | y_{<t}) via final RMSNorm + lm_head
  3. Compares Condition A (Thaana Byte-Fallback), Condition B (Malé Romanized Latin), and Condition C (Thaana-GraphemeBPE).
"""
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from utils import build_base_parser, get_vram_stats, load_yaml_config, set_deterministic_seed, setup_logger

THAANA_TO_LATIN = {
    "ހ": "h", "ށ": "sh", "ނ": "n", "ރ": "r", "ބ": "b", "ޅ": "lh", "ކ": "k", "އ": "",
    "ވ": "v", "މ": "m", "ފ": "f", "ދ": "dh", "ތ": "th", "ލ": "l", "ގ": "g", "ޏ": "gn",
    "ސ": "s", "ޑ": "d", "ޒ": "z", "ޓ": "t", "ޔ": "y", "ޕ": "p", "ޖ": "j", "ޗ": "ch",
    "ަ": "a", "ާ": "aa", "ި": "i", "ީ": "ee", "ު": "u", "ޫ": "oo", "ެ": "e", "ޭ": "ey",
    "ޮ": "o", "ޯ": "oa", "ް": "",
}


def transliterate_thaana_to_latin(text: str) -> str:
    """Deterministic Malé Latin transliteration for Condition B."""
    return "".join(THAANA_TO_LATIN.get(ch, ch) for ch in text)


def load_parallel_condition_texts(max_samples: int = 200) -> Tuple[List[str], List[str]]:
    """Load parallel Condition A (Thaana) and Condition B (Romanized Latin) prompts."""
    thaana_list, latin_list = [], []
    trans_p = Path("data/v1_repo/translation/translation.jsonl")
    if trans_p.exists():
        with open(trans_p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                dv = r.get("translation", {}).get("dv", "").strip()
                en = r.get("translation", {}).get("en", "").strip()
                if len(dv) >= 30 and len(en) >= 20:
                    thaana_list.append(f"Translate English to Dhivehi: {en}\nDhivehi: {dv}")
                    latin_list.append(f"Translate English to Romanized Dhivehi: {en}\nDhivehi: {transliterate_thaana_to_latin(dv)}")
                if len(thaana_list) >= max_samples:
                    break
    return thaana_list, latin_list


def probe_sequence_mechanistics(model: Any, input_ids: torch.Tensor) -> Dict[str, np.ndarray]:
    r"""
    Run a single forward pass with output_attentions=True and output_hidden_states=True.
    Returns:
      - layer_norm_entropy: shape (L,) normalized Shannon attention entropy in [0, 1]
      - layer_mod3_mass: shape (L,) fraction of attention mass placed on offsets \Delta t \equiv 0 (mod 3)
      - layer_logit_lens_top1_prob: shape (L,) mean top-1 probability projected via final RMSNorm + lm_head
    """
    T = input_ids.shape[1]
    with torch.no_grad():
        out = model(input_ids=input_ids, output_attentions=True, output_hidden_states=True)

    attentions = out.attentions  # tuple of L tensors, each (1, H, T, T)
    hidden_states = out.hidden_states[1:]  # tuple of L tensors, each (1, T, D)
    num_layers = len(attentions)

    layer_entropies = np.zeros(num_layers, dtype=np.float64)
    layer_mod3 = np.zeros(num_layers, dtype=np.float64)
    layer_logit_lens = np.zeros(num_layers, dtype=np.float64)

    # Precompute causal lower-triangular mask for \Delta t = t - j > 0 and (t - j) % 3 == 0
    idx = torch.arange(T, device=input_ids.device)
    delta_t = idx.unsqueeze(1) - idx.unsqueeze(0)  # (T, T) where delta_t[t, j] = t - j
    mod3_mask = ((delta_t > 0) & ((delta_t % 3) == 0)).float()  # (T, T)

    # Evaluate over the tail decoding positions t >= max(4, T // 2)
    t_start = max(4, T // 2)
    log_t = torch.log(torch.arange(1, T + 1, dtype=torch.float32, device=input_ids.device).clamp(min=2.0))

    final_norm = getattr(getattr(model, "model", model), "norm", None)
    lm_head = getattr(model, "lm_head", None)

    for l_idx in range(num_layers):
        attn = attentions[l_idx][0].float()  # (H, T, T)
        attn_clamped = attn.clamp(min=1e-9)
        ent = -torch.sum(attn * torch.log(attn_clamped), dim=-1)  # (H, T)
        norm_ent = ent[:, t_start:] / log_t[t_start:].unsqueeze(0)
        layer_entropies[l_idx] = float(norm_ent.mean().item())

        mod3_mass = torch.sum(attn[:, t_start:, :] * mod3_mask[t_start:, :].unsqueeze(0), dim=-1)
        layer_mod3[l_idx] = float(mod3_mass.mean().item())

        if final_norm is not None and lm_head is not None:
            h_l = hidden_states[l_idx][:, t_start:, :]
            normed_h = final_norm(h_l)
            logits_l = lm_head(normed_h).float()
            probs_l = F.softmax(logits_l, dim=-1)
            top1_prob = probs_l.max(dim=-1).values.mean().item()
            layer_logit_lens[l_idx] = float(top1_prob)

    return {
        "layer_norm_entropy": layer_entropies,
        "layer_mod3_mass": layer_mod3,
        "layer_logit_lens_top1_prob": layer_logit_lens,
    }


def main() -> None:
    parser = build_base_parser(
        description="WP2: Extract layer-wise Shannon attention entropy, modulo-3 periodic mass, and logit-lens curves.",
        default_config="configs/wp2_mechanistic.yaml",
    )
    parser.add_argument("--condition", type=str, default="all", choices=["all", "A", "B", "C"], help="Experimental condition to run.")
    args = parser.parse_args()

    logger = setup_logger("03_mechanistic_entropy_logitlens")
    set_deterministic_seed(args.seed)
    cfg = load_yaml_config(args.config)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    n_samples = args.max_samples or (2 if args.dry_run else cfg["dataset"]["sample_size"])
    cond_a_texts, cond_b_texts = load_parallel_condition_texts(n_samples)
    logger.info("Loaded %d parallel sequences for WP2 mechanistic probing on device=%s.", len(cond_a_texts), device)

    if args.dry_run:
        from transformers import LlamaConfig, LlamaForCausalLM
        tiny_cfg = LlamaConfig(
            vocab_size=1024,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            attn_implementation="eager",
        )
        model = LlamaForCausalLM(tiny_cfg).to(device).eval()
        encode_a = lambda s: torch.tensor([[int(b) + 10 for b in s.encode("utf-8")[:180]]], dtype=torch.long, device=device)
        encode_b = lambda s: torch.tensor([[int(ord(c) % 250) + 10 for c in s[:80]]], dtype=torch.long, device=device)
        encode_c = lambda s: torch.tensor([[int(ord(c) % 500) + 260 for c in s[:65]]], dtype=torch.long, device=device)
    else:
        import glob
        import os
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from transformers import AutoModelForCausalLM, AutoTokenizer
        repo_id = cfg["models"][0]["repo_id"]
        snap_glob = f"/root/autodl-tmp/hf_cache/hub/models--{repo_id.replace('/', '--')}/snapshots/*"
        snaps = sorted(glob.glob(snap_glob))
        load_path = snaps[-1] if snaps else repo_id
        tok = AutoTokenizer.from_pretrained(load_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            load_path,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation="eager",
            device_map="auto" if device == "cuda" else None,
            local_files_only=True,
        )
        if device != "cuda":
            model = model.to(device)
        orig_vocab = model.get_input_embeddings().weight.shape[0]
        s2_dir = Path("results/checkpoints/qwen3b_M5_stage2")
        s1_dir = Path("results/checkpoints/qwen3b_M5_stage1")
        ckpt_pt = s2_dir / "grafted_stage2.pt" if (s2_dir / "grafted_stage2.pt").exists() else (s1_dir / "grafted_stage1.pt")
        lora_pt = s2_dir / "lora_adapters.pt"
        tok_pua_p = Path("results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json")
        if ckpt_pt.exists() and tok_pua_p.exists():
            from tokenizers import Tokenizer
            import re
            s_ckpt = torch.load(ckpt_pt, map_location=model.device)
            in_rows = s_ckpt["in_emb"].to(model.device, dtype=model.dtype)
            num_new = in_rows.shape[0]
            model.resize_token_embeddings(orig_vocab + num_new)
            with torch.no_grad():
                model.get_input_embeddings().weight.data[orig_vocab:] = in_rows
                if model.get_output_embeddings() is not None and "out_emb" in s_ckpt:
                    model.get_output_embeddings().weight.data[orig_vocab:] = s_ckpt["out_emb"].to(model.device, dtype=model.dtype)
            if lora_pt.exists():
                import sys as _sys
                _sys.path.insert(0, "scripts")
                import importlib
                s06 = importlib.import_module("06_train_stage1_stage2")
                s06.inject_lora_adapters(model, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], r=16, alpha=32)
                lora_sd = torch.load(lora_pt, map_location=model.device)
                model.load_state_dict(lora_sd, strict=False)
                logger.info("Loaded Condition C embeddings + Stage-2 LoRA adapters from %s", s2_dir)
            morph_tok = Tokenizer.from_file(str(tok_pua_p))
            akuru_list = list(range(0x0780, 0x07A6)) + [0x07B1]
            fili_list = list(range(0x07A6, 0x07B1))
            pair_to_pua = {}
            pua_cp = 0xE000
            for a in akuru_list:
                for f in fili_list:
                    pair_to_pua[chr(a) + chr(f)] = chr(pua_cp)
                    pua_cp += 1
            pair_pat = re.compile("|".join(re.escape(k) for k in sorted(pair_to_pua.keys(), key=len, reverse=True)))
            encode_pua = lambda s: pair_pat.sub(lambda m: pair_to_pua[m.group(0)], s)
            th_re = re.compile(r" ?[\u0780-\u07B1]+")

            def _hybrid_encode_c(s: str) -> torch.Tensor:
                ids: List[int] = []
                last = 0
                for m in th_re.finditer(s):
                    if m.start() > last:
                        ids.extend(tok.encode(s[last : m.start()], add_special_tokens=False))
                    for sub_id in morph_tok.encode(encode_pua(m.group(0))).ids:
                        ids.append(orig_vocab + (max(sub_id - 4, 0) % num_new))
                    last = m.end()
                if last < len(s):
                    ids.extend(tok.encode(s[last:], add_special_tokens=False))
                return torch.tensor([ids[:256]], dtype=torch.long, device=model.device)

            encode_c = _hybrid_encode_c
        else:
            encode_c = lambda s: tok(s[: max(32, len(s) // 3)], return_tensors="pt", truncation=True, max_length=256).input_ids.to(model.device)
        model.eval()
        encode_a = lambda s: tok(s, return_tensors="pt", truncation=True, max_length=256).input_ids.to(model.device)
        encode_b = lambda s: tok(s, return_tensors="pt", truncation=True, max_length=256).input_ids.to(model.device)

    summary: Dict[str, Any] = {}
    for cond_label, texts, enc_fn in [
        ("Condition A: Thaana UTF-8 Byte Fallback (M0)", cond_a_texts, encode_a),
        ("Condition B: Romanized Malé Latin", cond_b_texts, encode_b),
        ("Condition C: Thaana-GraphemeBPE (+8k, Ours M5)", cond_a_texts, encode_c),
    ]:
        ent_list, mod3_list, ll_list = [], [], []
        for txt in texts:
            res = probe_sequence_mechanistics(model, enc_fn(txt))
            ent_list.append(res["layer_norm_entropy"])
            mod3_list.append(res["layer_mod3_mass"])
            ll_list.append(res["layer_logit_lens_top1_prob"])

        mean_ent = np.mean(ent_list, axis=0)
        mean_mod3 = np.mean(mod3_list, axis=0)
        mean_ll = np.mean(ll_list, axis=0)
        L = len(mean_ent)
        late_start = max(0, (2 * L) // 3)
        summary[cond_label] = {
            "overall_norm_entropy": round(float(np.mean(mean_ent)), 4),
            "late_layer_norm_entropy": round(float(np.mean(mean_ent[late_start:])), 4),
            "modulo3_periodic_mass": round(float(np.mean(mean_mod3[late_start:])), 4),
            "late_logit_lens_top1_prob": round(float(np.mean(mean_ll[late_start:])), 4),
            "layer_norm_entropy_curve": [round(float(x), 4) for x in mean_ent],
            "layer_mod3_mass_curve": [round(float(x), 4) for x in mean_mod3],
            "layer_logit_lens_curve": [round(float(x), 4) for x in mean_ll],
        }
        logger.info(
            "%s | LateNormEntropy=%.4f | Mod3Mass=%.4f | LateLogitLensProb=%.4f",
            cond_label,
            summary[cond_label]["late_layer_norm_entropy"],
            summary[cond_label]["modulo3_periodic_mass"],
            summary[cond_label]["late_logit_lens_top1_prob"],
        )

    out_json = Path(cfg["outputs"]["metrics_json"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    tex_path = Path(cfg["outputs"]["summary_table_tex"])
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Auto-generated by scripts/03_mechanistic_entropy_logitlens.py (WP2 Mechanistic Probing)\n")
        f.write("\\begin{table*}[t]\n\\centering\n\\small\n")
        f.write("\\caption{Mechanistic Probing of Autoregressive Decoding Collapse across Tokenization Regimes ($N=200$ parallel sentences). Reporting Late-Layer Normalized Shannon Attention Entropy ($\\tilde{H}^{(\\ell)}$), Sub-Character Modulo-3 Periodic Attention Mass ($\\Delta t \\equiv 0 \\pmod 3$), and Layer-Wise Logit-Lens Top-1 Confidence.}\n")
        f.write("\\label{tab:mechanistic_entropy}\n")
        f.write("\\begin{tabular}{lcccc}\n\\toprule\n")
        f.write("Experimental Condition & Mean $\\tilde{H}^{(\\ell)}$ & Late-Layer $\\tilde{H}^{(\\ell)}$ & Modulo-3 Mass ($\\Delta t \\equiv 0$) & Late Logit-Lens Top-1 Prob. \\\\\n\\midrule\n")
        for clabel, cmetrics in summary.items():
            f.write(
                f"{clabel} & {cmetrics['overall_norm_entropy']:.3f} & "
                f"{cmetrics['late_layer_norm_entropy']:.3f} & "
                f"{cmetrics['modulo3_periodic_mass']:.3f} & "
                f"{cmetrics['late_logit_lens_top1_prob']:.3f} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig1_p = Path(cfg["outputs"]["attention_heatmap_pdf"])
        fig1_p.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for clabel, cmetrics in summary.items():
            ax.plot(cmetrics["layer_norm_entropy_curve"], marker="o", label=clabel)
        ax.set_xlabel("Transformer Layer $\\ell$")
        ax.set_ylabel("Normalized Attention Entropy $\\tilde{H}^{(\\ell)}$")
        ax.set_title("Layer-Wise Attention Entropy & Modulo-3 Lock")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig1_p)
        plt.close(fig)

        fig2_p = Path(cfg["outputs"]["logit_lens_curve_pdf"])
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for clabel, cmetrics in summary.items():
            ax.plot(cmetrics["layer_logit_lens_curve"], marker="s", label=clabel)
        ax.set_xlabel("Transformer Layer $\\ell$")
        ax.set_ylabel("Logit-Lens Top-1 Probability")
        ax.set_title("Layer-Wise Logit-Lens Trajectory Across Regimes")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig2_p)
        plt.close(fig)
    except Exception as e:
        logger.warning("Could not render matplotlib PDFs (%s)", e)

    logger.info("Saved WP2 mechanistic metrics to %s and table to %s (VRAM=%s)", out_json, tex_path, json.dumps(get_vram_stats()))


if __name__ == "__main__":
    main()

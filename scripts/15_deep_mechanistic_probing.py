#!/usr/bin/env python3
"""
Deep Mechanistic Probing across all 36 layers of Qwen2.5-3B (M0, M0-SFT, M2-SFT, M5, M5-SFT):
  - Pillar 1: Layer-wise length-normalized attention entropy (N=200), Layers 8-13 valley
  - Pillar 2: Layer-wise Logit Lens Top-1 prob & Incomplete UTF-8 Byte-Fragment Rate (%)
  - Pillar 3: Cross-Lingual Linear CKA, DV->EN Recall@1/5, 5-Fold Linear Probe Acc, Anisotropy
  - Pillar 4: Step-by-step Decoding Limit-Cycle Trace S_t & predictive entropy H(p_t) (t=1..128)
Outputs:
  - results/wp2_deep_mechanistic_probing.json
  - figures/fig_wp2_mechanistic_4panel.pdf
"""
import argparse
import collections
import importlib.util
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

_SPEC06 = importlib.util.spec_from_file_location("wp3_06", str(Path(__file__).parent / "06_train_stage1_stage2.py"))
assert _SPEC06 and _SPEC06.loader
wp3 = importlib.util.module_from_spec(_SPEC06)
_SPEC06.loader.exec_module(wp3)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    hsic_xx = np.linalg.norm(Xc.T @ Xc, ord="fro")
    hsic_yy = np.linalg.norm(Yc.T @ Yc, ord="fro")
    denom = hsic_xx * hsic_yy
    return float(hsic_xy / denom) if denom > 1e-12 else 0.0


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


def load_parallel_200(seed: int = 42) -> List[Tuple[str, str]]:
    rows = [json.loads(l) for l in open("data/v1_repo/translation/translation.jsonl", "r", encoding="utf-8") if l.strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    return [(r["translation"]["en"].strip(), r["translation"]["dv"].strip()) for r in rows[:200]]


def load_domain_300(seed: int = 42) -> Tuple[List[str], np.ndarray, List[str]]:
    rows = [json.loads(l) for l in open("data/v1_repo/context_qa/data/dhivehi_squad.jsonl", "r", encoding="utf-8") if l.strip()]
    by_cat: Dict[str, List[str]] = collections.defaultdict(list)
    seen_ctx = set()
    for r in rows:
        cat = str(r.get("category") or "unknown")
        ctx = str(r.get("context") or "").strip()
        if ctx and ctx not in seen_ctx:
            seen_ctx.add(ctx)
            by_cat[cat].append(ctx[:500])
    top_cats = [c for c, _ in sorted(by_cat.items(), key=lambda kv: len(kv[1]), reverse=True)[:4]]
    rng = random.Random(seed)
    texts, labels = [], []
    per_cat = 300 // max(len(top_cats), 1)
    for ci, cat in enumerate(top_cats):
        pool = by_cat[cat]
        rng.shuffle(pool)
        for t in pool[:per_cat]:
            texts.append(t)
            labels.append(ci)
    return texts, np.array(labels), top_cats


def load_variant_model(base_model_path: str, variant: str, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base_tok = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="auto",
        local_files_only=True,
    )
    orig_vocab, hidden_dim = model.get_input_embeddings().weight.shape
    morph_tok_path = Path("results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json")
    pieces: List[str] = []
    ablation_id = "M0"

    if variant in ("M2_SFT", "M5_stage2", "M5_SFT"):
        ablation_id = "M2" if "M2" in variant else "M5"
        init_name = "mean" if "M2" in variant else "focus_tokalign"
        init_ckpt = torch.load(f"results/checkpoints/qwen3b_init_{init_name}/grafted_embeddings.pt", map_location="cpu")
        pieces = init_ckpt["pieces"]
        num_new = len(pieces)

        ckpt_dir = Path("results/checkpoints") / ("qwen3b_M5_stage2" if variant == "M5_stage2" else f"sft_qwen3b_{variant}")
        emb_file = ckpt_dir / ("grafted_stage2.pt" if variant == "M5_stage2" else "grafted_sft.pt")
        emb_ckpt = torch.load(emb_file, map_location="cpu")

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

        lora_file = ckpt_dir / "lora_adapters.pt"
        if lora_file.exists():
            wp3.inject_lora_adapters(model, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], r=16, alpha=32)
            model.load_state_dict(torch.load(lora_file, map_location=model.device), strict=False)
    elif variant == "M0_SFT":
        lora_file = Path("results/checkpoints/sft_qwen3b_M0_SFT/lora_adapters.pt")
        if lora_file.exists():
            wp3.inject_lora_adapters(model, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], r=16, alpha=32)
            model.load_state_dict(torch.load(lora_file, map_location=model.device), strict=False)

    model.eval()
    htok = wp3.HybridGraftedTokenizer(base_tok, ablation_id, orig_vocab, pieces, morph_tok_path, is_llama=False, is_gemma=False)
    return model, base_tok, htok, orig_vocab


def probe_variant(base_model_path: str, variant: str, par_200, dom_texts, dom_labels, device: torch.device) -> Dict[str, Any]:
    model, base_tok, htok, orig_vocab = load_variant_model(base_model_path, variant, device)
    total_vocab = model.get_input_embeddings().weight.shape[0]
    n_layers = model.config.num_hidden_layers
    byte_mask = build_incomplete_byte_mask(base_tok, total_vocab, orig_vocab, device)
    final_norm = model.model.norm
    lm_head = model.get_output_embeddings()

    # Pillars 1, 2, 3a on N=200 parallel (EN, DV)
    ent_curves = np.zeros(n_layers, dtype=np.float64)
    ll_top1_curves = np.zeros(n_layers, dtype=np.float64)
    ll_byte_curves = np.zeros(n_layers, dtype=np.float64)
    dv_embs = [[] for _ in range(n_layers)]
    en_embs = [[] for _ in range(n_layers)]

    with torch.no_grad():
        for en_t, dv_t in par_200:
            dv_ids = torch.tensor([htok.encode(dv_t, max_len=192, append_eos=False)], dtype=torch.long, device=device)
            out_dv = model(input_ids=dv_ids, output_attentions=True, output_hidden_states=True, use_cache=False)
            seq_len = dv_ids.shape[1]
            log_T = math.log(max(seq_len, 2))
            for l in range(n_layers):
                att = out_dv.attentions[l][0].float().clamp(min=1e-12)
                ent = -(att * att.log()).sum(dim=-1).mean() / log_T
                ent_curves[l] += float(ent.item())

                h_l = out_dv.hidden_states[l + 1]
                logits_l = lm_head(final_norm(h_l))[0].float()
                probs_l = F.softmax(logits_l, dim=-1)
                top1_p, top1_id = probs_l.max(dim=-1)
                ll_top1_curves[l] += float(top1_p.mean().item())
                ll_byte_curves[l] += float(byte_mask[top1_id].float().mean().item())

                dv_embs[l].append(h_l[0].float().mean(dim=0).cpu().numpy())

            en_ids = torch.tensor([htok.encode(en_t, max_len=192, append_eos=False)], dtype=torch.long, device=device)
            out_en = model(input_ids=en_ids, output_hidden_states=True, use_cache=False)
            for l in range(n_layers):
                en_embs[l].append(out_en.hidden_states[l + 1][0].float().mean(dim=0).cpu().numpy())

    ent_curves /= len(par_200)
    ll_top1_curves /= len(par_200)
    ll_byte_curves = (ll_byte_curves / len(par_200)) * 100.0

    # Pillar 3a: CKA, Recall@1, Recall@5, Anisotropy
    cka_curve, r1_curve, r5_curve, aniso_curve = [], [], [], []
    for l in range(n_layers):
        X = np.stack(dv_embs[l], axis=0)
        Y = np.stack(en_embs[l], axis=0)
        cka_curve.append(round(linear_cka(X, Y), 4))
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        Yn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-8)
        sim = Xn @ Yn.T
        ranks = np.argsort(-sim, axis=1)
        r1 = np.mean([i == ranks[i, 0] for i in range(len(X))]) * 100.0
        r5 = np.mean([i in ranks[i, :5] for i in range(len(X))]) * 100.0
        r1_curve.append(round(float(r1), 2))
        r5_curve.append(round(float(r5), 2))
        cos_dv = Xn @ Xn.T
        n = len(X)
        aniso = (cos_dv.sum() - n) / max(n * (n - 1), 1)
        aniso_curve.append(round(float(aniso), 4))

    # Pillar 3b: 5-Fold Linear Probe Accuracy on N=300 multi-domain items
    dom_embs = [[] for _ in range(n_layers)]
    with torch.no_grad():
        for txt in dom_texts:
            d_ids = torch.tensor([htok.encode(txt, max_len=192, append_eos=False)], dtype=torch.long, device=device)
            out_d = model(input_ids=d_ids, output_hidden_states=True, use_cache=False)
            for l in range(n_layers):
                dom_embs[l].append(out_d.hidden_states[l + 1][0].float().mean(dim=0).cpu().numpy())

    probe_acc_curve = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for l in range(n_layers):
        Xd = np.stack(dom_embs[l], axis=0)
        Xd = Xd / (np.linalg.norm(Xd, axis=1, keepdims=True) + 1e-8)
        accs = []
        for tr_i, te_i in skf.split(Xd, dom_labels):
            clf = LogisticRegression(max_iter=300, C=1.0)
            clf.fit(Xd[tr_i], dom_labels[tr_i])
            accs.append(float(clf.score(Xd[te_i], dom_labels[te_i])))
        probe_acc_curve.append(round(100.0 * sum(accs) / len(accs), 2))

    # Pillar 4: Batched Step-by-Step Decoding Limit-Cycle Trace (N=100 EN->DV, t=1..128)
    s_t_sum = np.zeros(128, dtype=np.float64)
    h_t_sum = np.zeros(128, dtype=np.float64)
    cnt_t = np.zeros(128, dtype=np.float64)
    p4_prompts = [htok.format_chat(f"Translate English to Dhivehi: {en_t}") for en_t, _ in par_200[:100]]
    p4_bs = 20
    with torch.no_grad():
        for start in range(0, len(p4_prompts), p4_bs):
            b_prompts = p4_prompts[start : start + p4_bs]
            enc_list = [htok.encode(p, max_len=256, append_eos=False) for p in b_prompts]
            max_l = max(len(x) for x in enc_list)
            bs = len(enc_list)
            cur_ids = torch.full((bs, max_l), htok.pad_id, dtype=torch.long, device=device)
            cur_mask = torch.zeros((bs, max_l), dtype=torch.long, device=device)
            for bi, seq in enumerate(enc_list):
                cur_ids[bi, max_l - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                cur_mask[bi, max_l - len(seq) :] = 1
            past_kv = None
            finished = torch.zeros(bs, dtype=torch.bool, device=device)
            hist_h: List[torch.Tensor] = []  # each (bs, D)

            for t in range(128):
                out_g = model(input_ids=cur_ids, attention_mask=cur_mask, past_key_values=past_kv, use_cache=True, output_hidden_states=True)
                past_kv = out_g.past_key_values
                h_last = F.normalize(out_g.hidden_states[-1][:, -1, :].float(), p=2, dim=-1)  # (bs, D)
                logits_t = out_g.logits[:, -1, :].float()
                probs_t = F.softmax(logits_t, dim=-1).clamp(min=1e-12)
                ent_t = -(probs_t * probs_t.log()).sum(dim=-1)  # (bs,)

                if hist_h:
                    prev_mat = torch.stack(hist_h[-16:], dim=1)  # (bs, K, D)
                    s_vals = torch.bmm(prev_mat, h_last.unsqueeze(-1)).squeeze(-1).max(dim=1).values  # (bs,)
                else:
                    s_vals = torch.zeros(bs, dtype=torch.float32, device=device)

                active = ~finished
                s_t_sum[t] += float(s_vals[active].sum().item())
                h_t_sum[t] += float(ent_t[active].sum().item())
                cnt_t[t] += float(active.sum().item())
                hist_h.append(h_last)
                if len(hist_h) > 16:
                    hist_h.pop(0)

                next_toks = torch.argmax(logits_t, dim=-1)
                for bi in range(bs):
                    if not finished[bi] and int(next_toks[bi].item()) in htok.stop_ids:
                        finished[bi] = True
                if finished.all():
                    break
                cur_ids = next_toks.unsqueeze(-1)
                cur_mask = torch.cat([cur_mask, (~finished).long().unsqueeze(-1)], dim=1)
            del past_kv, out_g, hist_h
            torch.cuda.empty_cache()

    s_t_curve = [round(float(s_t_sum[t] / max(cnt_t[t], 1.0)), 4) for t in range(128)]
    h_t_curve = [round(float(h_t_sum[t] / max(cnt_t[t], 1.0)), 4) for t in range(128)]

    del model
    torch.cuda.empty_cache()

    return {
        "variant": variant,
        "pillar1_attention_entropy_curve": [round(float(x), 4) for x in ent_curves],
        "pillar1_layers_8_13_mean_entropy": round(float(np.mean(ent_curves[8:14])), 4),
        "pillar2_logit_lens_top1_curve": [round(float(x), 4) for x in ll_top1_curves],
        "pillar2_incomplete_byte_rate_curve": [round(float(x), 2) for x in ll_byte_curves],
        "pillar3_cross_lingual_cka_curve": cka_curve,
        "pillar3_dven_recall1_curve": r1_curve,
        "pillar3_dven_recall5_curve": r5_curve,
        "pillar3_linear_probe_acc_curve": probe_acc_curve,
        "pillar3_anisotropy_curve": aniso_curve,
        "pillar4_limit_cycle_st_curve": s_t_curve,
        "pillar4_pred_entropy_ht_curve": h_t_curve,
    }


def plot_4panel(all_res: Dict[str, Any], out_pdf: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"M0": "#d62728", "M0_SFT": "#ff7f0e", "M2_SFT": "#9467bd", "M5": "#1f77b4", "M5_SFT": "#2ca02c"}
    labels = {"M0": "M0 (Vanilla)", "M0_SFT": "M0-SFT", "M2_SFT": "M2-SFT (Mean)", "M5": "M5 (Mono S2)", "M5_SFT": "M5-SFT (FOCUS)"}

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    layers = list(range(36))
    steps = list(range(1, 129))

    # Panel A: Attention Entropy
    ax = axes[0, 0]
    ax.axvspan(8, 13, color="#e0e0e0", alpha=0.5, label="Layers 8–13 Valley")
    for k, d in all_res.items():
        ax.plot(layers, d["pillar1_attention_entropy_curve"], label=labels.get(k, k), color=colors.get(k), lw=2)
    ax.set_title("(a) Pillar 1: Layer-Wise Attention Entropy")
    ax.set_xlabel("Layer $\\ell$")
    ax.set_ylabel("Normalized Entropy $\\tilde{H}_\\ell$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel B: Logit Lens Top-1 & Byte Fragment Rate
    ax = axes[0, 1]
    for k, d in all_res.items():
        ax.plot(layers, d["pillar2_logit_lens_top1_curve"], label=f"{labels.get(k,k)} Top1", color=colors.get(k), lw=2)
        ax.plot(layers, [x / 100.0 for x in d["pillar2_incomplete_byte_rate_curve"]], linestyle="--", color=colors.get(k), alpha=0.65, lw=1.4)
    ax.set_title("(b) Pillar 2: Logit Lens Top-1 (solid) & Byte Frag Rate (dashed)")
    ax.set_xlabel("Layer $\\ell$")
    ax.set_ylabel("Probability / Rate")
    ax.grid(alpha=0.25)

    # Panel C: Cross-Lingual CKA & Linear Probe Acc
    ax = axes[1, 0]
    for k, d in all_res.items():
        ax.plot(layers, d["pillar3_cross_lingual_cka_curve"], label=f"{labels.get(k,k)} CKA", color=colors.get(k), lw=2)
        ax.plot(layers, [x / 100.0 for x in d["pillar3_linear_probe_acc_curve"]], linestyle=":", color=colors.get(k), lw=1.8)
    ax.set_title("(c) Pillar 3: Cross-Lingual CKA (solid) & 5-Fold Probe Acc (dotted)")
    ax.set_xlabel("Layer $\\ell$")
    ax.set_ylabel("Score [0–1]")
    ax.grid(alpha=0.25)

    # Panel D: Decoding Limit-Cycle Trace S_t
    ax = axes[1, 1]
    for k, d in all_res.items():
        ax.plot(steps, d["pillar4_limit_cycle_st_curve"], label=labels.get(k, k), color=colors.get(k), lw=2)
    ax.set_title("(d) Pillar 4: Decoding Limit-Cycle Similarity $S_t$ ($t=1\\dots128$)")
    ax.set_xlabel("Decoding Step $t$")
    ax.set_ylabel("Max Cosine $S_t$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_pdf, dpi=300)
    print(f"Saved 4-panel figure -> {out_pdf}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model-path", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    par_200 = load_parallel_200(42)
    dom_texts, dom_labels, top_cats = load_domain_300(42)

    variants = ["M0", "M0_SFT", "M2_SFT", "M5_stage2", "M5_SFT"]
    out: Dict[str, Any] = {"categories": top_cats, "variants": {}}
    for v in variants:
        if v == "M0_SFT" and not Path("results/checkpoints/sft_qwen3b_M0_SFT/lora_adapters.pt").exists():
            print("Skipping M0_SFT (no lora_adapters.pt)")
            continue
        if v in ("M2_SFT", "M5_SFT") and not Path(f"results/checkpoints/sft_qwen3b_{v}/lora_adapters.pt").exists():
            print(f"Skipping {v} (no lora_adapters.pt)")
            continue
        print(f"=== Probing {v} ===")
        out["variants"][v] = probe_variant(args.base_model_path, v, par_200, dom_texts, dom_labels, device)

    out_json = Path("results/wp2_deep_mechanistic_probing.json")
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_4panel(out["variants"], Path("figures/fig_wp2_mechanistic_4panel.pdf"))
    print(f"Saved deep mechanistic probing -> {out_json}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Extended Closing Experiments Runner:
  - Task 1 (wp2_m5_sft): WP2 mechanistic attention & entropy pass on Qwen2.5-3B M5-SFT (N=200),
    appending Condition_D_Thaana_GraphemeBPE_M5_SFT to results/wp2_mechanistic_metrics.json.
  - Task 2 (four_task_eval): DV->EN Reverse Translation (N=500, seed=42) + MCQ 4-Way LogProb &
    Greedy Gen Accuracy (N=500 stratified, seed=42), saving predictions and updating
    results/wp3_four_task_matrix.json.
"""
import argparse
import importlib.util
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sacrebleu.metrics import BLEU, CHRF

CHRF_METRIC = CHRF(word_order=2)
BLEU_METRIC = BLEU()

_SPEC06 = importlib.util.spec_from_file_location("wp3_06", str(Path(__file__).parent / "06_train_stage1_stage2.py"))
assert _SPEC06 and _SPEC06.loader
wp3 = importlib.util.module_from_spec(_SPEC06)
_SPEC06.loader.exec_module(wp3)

_SPEC09 = importlib.util.spec_from_file_location("wp3_09", str(Path(__file__).parent / "09_train_sft_comparison.py"))
assert _SPEC09 and _SPEC09.loader
sft09 = importlib.util.module_from_spec(_SPEC09)
_SPEC09.loader.exec_module(sft09)


def run_wp2_m5_sft(base_model_path: str) -> None:
    _SPEC03 = importlib.util.spec_from_file_location("wp2_03", str(Path(__file__).parent / "03_mechanistic_entropy_logitlens.py"))
    assert _SPEC03 and _SPEC03.loader
    wp2 = importlib.util.module_from_spec(_SPEC03)
    _SPEC03.loader.exec_module(wp2)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tokenizers import Tokenizer

    cfg = wp3.load_yaml_config("configs/wp2_mechanistic.yaml")
    n_samples = cfg["dataset"]["sample_size"]
    cond_a_texts, _ = wp2.load_parallel_condition_texts(max_samples=n_samples)

    tok = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="auto",
        local_files_only=True,
    )
    orig_vocab = model.get_input_embeddings().weight.shape[0]
    sft_dir = Path("results/checkpoints/sft_qwen3b_M5_SFT")
    ckpt = torch.load(sft_dir / "grafted_sft.pt", map_location=model.device)
    in_rows = ckpt["in_emb"].to(model.device, dtype=model.dtype)
    num_new = in_rows.shape[0]
    model.resize_token_embeddings(orig_vocab + num_new)
    with torch.no_grad():
        model.get_input_embeddings().weight.data[orig_vocab:] = in_rows
        if model.get_output_embeddings() is not None and "out_emb" in ckpt:
            model.get_output_embeddings().weight.data[orig_vocab:] = ckpt["out_emb"].to(model.device, dtype=model.dtype)

    wp3.inject_lora_adapters(model, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], r=16, alpha=32)
    lora_sd = torch.load(sft_dir / "lora_adapters.pt", map_location=model.device)
    model.load_state_dict(lora_sd, strict=False)
    model.eval()

    morph_tok = Tokenizer.from_file("results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json")
    encode_pua = wp3.build_pua_encoder()

    def encode_d(s: str) -> torch.Tensor:
        ids: List[int] = []
        last = 0
        for m in wp3.THAANA_SPAN_RE.finditer(s):
            if m.start() > last:
                ids.extend(tok.encode(s[last : m.start()], add_special_tokens=False))
            for sub_id in morph_tok.encode(encode_pua(m.group(0))).ids:
                ids.append(orig_vocab + (max(sub_id - 4, 0) % num_new))
            last = m.end()
        if last < len(s):
            ids.extend(tok.encode(s[last:], add_special_tokens=False))
        return torch.tensor([ids[:256]], dtype=torch.long, device=model.device)

    ent_list, mod3_list, ll_list = [], [], []
    for txt in cond_a_texts:
        res = wp2.probe_sequence_mechanistics(model, encode_d(txt))
        ent_list.append(res["layer_norm_entropy"])
        mod3_list.append(res["layer_mod3_mass"])
        ll_list.append(res["layer_logit_lens_top1_prob"])

    mean_ent = np.mean(ent_list, axis=0)
    mean_mod3 = np.mean(mod3_list, axis=0)
    mean_ll = np.mean(ll_list, axis=0)
    L = len(mean_ent)
    late_start = max(0, (2 * L) // 3)

    cond_d = {
        "overall_norm_entropy": round(float(np.mean(mean_ent)), 4),
        "late_layer_norm_entropy": round(float(np.mean(mean_ent[late_start:])), 4),
        "modulo3_periodic_mass": round(float(np.mean(mean_mod3[late_start:])), 4),
        "late_logit_lens_top1_prob": round(float(np.mean(mean_ll[late_start:])), 4),
        "layer_norm_entropy_curve": [round(float(x), 4) for x in mean_ent],
        "layer_mod3_mass_curve": [round(float(x), 4) for x in mean_mod3],
        "layer_logit_lens_curve": [round(float(x), 4) for x in mean_ll],
    }

    wp2_path = Path("results/wp2_mechanistic_metrics.json")
    metrics = json.loads(wp2_path.read_text(encoding="utf-8")) if wp2_path.exists() else {}
    metrics["Condition_D_Thaana_GraphemeBPE_M5_SFT"] = cond_d
    wp2_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Saved Condition_D_Thaana_GraphemeBPE_M5_SFT:", {k: v for k, v in cond_d.items() if not isinstance(v, list)})


def load_dven_slice(n: int = 500, seed: int = 42) -> List[Dict[str, str]]:
    rows = [json.loads(l) for l in open("data/v1_repo/translation/translation.jsonl", "r", encoding="utf-8") if l.strip()]
    rng = random.Random(seed)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    out = []
    for i in idxs[:n]:
        tr = rows[i]["translation"]
        out.append({"id": str(rows[i].get("id", i)), "dv": tr["dv"].strip(), "en": tr["en"].strip()})
    return out


def load_mcq_slice(n: int = 500, seed: int = 42) -> List[Dict[str, Any]]:
    rows = [json.loads(l) for l in open("data/v1_repo/mcq/data/mcq_dataset_v2.jsonl", "r", encoding="utf-8") if l.strip()]
    rng = random.Random(seed)
    by_src: Dict[str, List[dict]] = {}
    for r in rows:
        by_src.setdefault(str(r.get("source_file", "other")), []).append(r)
    for b in by_src.values():
        rng.shuffle(b)
    sel: List[dict] = []
    keys = sorted(by_src.keys())
    rng.shuffle(keys)
    while len(sel) < n and any(by_src.values()):
        for k in keys:
            if by_src[k] and len(sel) < n:
                sel.append(by_src[k].pop())
    return sel[:n]


def parse_mcq_choice(text: str) -> str:
    t = text.strip()
    m = re.search(r"\b([A-Da-d])\b", t)
    if m:
        return m.group(1).upper()
    thaana_map = {"ހ": "A", "ށ": "B", "ނ": "C", "ރ": "D"}
    for k, v in thaana_map.items():
        if k in t[:16]:
            return v
    if t and t[0].upper() in ("A", "B", "C", "D"):
        return t[0].upper()
    return "?"


def run_four_task_eval(base_model_path: str, model_tag: str, variant: str, batch_size: int = 32) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_gemma2 = "gemma-2" in base_model_path.lower() or model_tag == "gemma2b"
    is_gemma3 = "gemma-3" in base_model_path.lower() or model_tag == "gemma3_270m"
    is_gemma = is_gemma2 or is_gemma3

    base_tok = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
    load_kw: Dict[str, Any] = {"local_files_only": True, "device_map": "auto"}
    if is_gemma2:
        load_kw["attn_implementation"] = "eager"
    if "SFT" in variant:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
        )
    else:
        load_kw["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kw)
    orig_vocab, hidden_dim = model.get_input_embeddings().weight.shape
    morph_tok_path = Path("results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json")
    pieces: List[str] = []
    num_new = 0
    ablation_id = "M0"

    if variant in ("M5_stage2", "M2_SFT", "M5_SFT"):
        ablation_id = "M2" if "M2" in variant else "M5"
        init_name = "mean" if "M2" in variant else "focus_tokalign"
        init_ckpt = torch.load(f"results/checkpoints/{model_tag}_init_{init_name}/grafted_embeddings.pt", map_location="cpu")
        pieces = init_ckpt["pieces"]
        num_new = len(pieces)

        ckpt_dir = Path("results/checkpoints") / (f"{model_tag}_M5_stage2" if variant == "M5_stage2" else f"sft_{model_tag}_{variant}")
        emb_file = ckpt_dir / ("grafted_stage2.pt" if variant == "M5_stage2" else "grafted_sft.pt")
        emb_ckpt = torch.load(emb_file, map_location="cpu")

        orig_in = model.get_input_embeddings().weight.data.clone()
        orig_out = model.get_output_embeddings().weight.data.clone()
        if is_gemma2 and getattr(model.config, "tie_word_embeddings", True):
            model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
            with torch.no_grad():
                model.get_input_embeddings().weight.data[:orig_vocab] = orig_in
                model.get_input_embeddings().weight.data[orig_vocab:] = emb_ckpt["in_emb"].to(orig_in.device, dtype=orig_in.dtype)
            model.tie_weights()
        else:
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
        ckpt_dir = Path("results/checkpoints") / f"sft_{model_tag}_M0_SFT"
        lora_file = ckpt_dir / "lora_adapters.pt"
        if lora_file.exists():
            wp3.inject_lora_adapters(model, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], r=16, alpha=32)
            model.load_state_dict(torch.load(lora_file, map_location=model.device), strict=False)

    model.eval()
    out_mod = model.get_output_embeddings()
    if out_mod is not None:
        out_mod.register_forward_pre_hook(lambda m, a: (a[0].to(out_mod.weight.dtype),) + a[1:])
    htok = wp3.HybridGraftedTokenizer(base_tok, ablation_id, orig_vocab, pieces, morph_tok_path, is_llama=False, is_gemma=is_gemma)

    # 1. DV -> EN Reverse Translation (N=500, seed=42)
    dven_items = load_dven_slice(500, 42)
    dven_prompts = [htok.format_chat(f"Translate the following Dhivehi text into English:\nDhivehi: {it['dv']}\nEnglish:") for it in dven_items]
    dven_gens = sft09.batched_greedy_generate_proto(
        model, lambda s: htok.encode(s, max_len=384, append_eos=False), htok.decode,
        htok.pad_id, htok.stop_ids, dven_prompts, device, batch_size=batch_size, max_new_tokens=128,
        repetition_penalty=1.0, no_repeat_ngram_size=0,
    )
    pred_dir = Path("results/predictions")
    pred_dir.mkdir(parents=True, exist_ok=True)
    dven_hyps, dven_refs, dven_loops = [], [], []
    with open(pred_dir / f"{model_tag}_{variant}_dven.jsonl", "w", encoding="utf-8") as f:
        for it, (ptxt, gids) in zip(dven_items, dven_gens):
            lp = 1 if wp3.has_oscillation_loop(ptxt, gids) else 0
            dven_loops.append(lp)
            dven_hyps.append(ptxt)
            dven_refs.append(it["en"])
            f.write(json.dumps({"id": it["id"], "dv": it["dv"], "target_en": it["en"], "prediction": ptxt, "loop": bool(lp)}, ensure_ascii=False) + "\n")

    dven_chrf = round(CHRF_METRIC.corpus_score(dven_hyps, [dven_refs]).score, 2)
    dven_bleu = round(BLEU_METRIC.corpus_score(dven_hyps, [dven_refs]).score, 2)
    dven_loop_pct = round(100.0 * sum(dven_loops) / max(len(dven_loops), 1), 1)

    # 2. MCQ (N=500 stratified, seed=42): Greedy Gen Acc + 4-Way LogProb Acc
    mcq_items = load_mcq_slice(500, 42)
    mcq_prompts = []
    for it in mcq_items:
        opts_str = "\n".join(it["options"])
        mcq_prompts.append(htok.format_chat(f"ސުވާލު: {it['question']}\n{opts_str}\nޖަވާބު (A/B/C/D):"))

    mcq_gens = sft09.batched_greedy_generate_proto(
        model, lambda s: htok.encode(s, max_len=384, append_eos=False), htok.decode,
        htok.pad_id, htok.stop_ids, mcq_prompts, device, batch_size=batch_size, max_new_tokens=16,
        repetition_penalty=1.0, no_repeat_ngram_size=0,
    )

    gen_correct, lp_correct = 0, 0
    letters = ["A", "B", "C", "D"]
    with open(pred_dir / f"{model_tag}_{variant}_mcq.jsonl", "w", encoding="utf-8") as fm, torch.no_grad():
        for idx_m, (it, (ptxt, _)) in enumerate(zip(mcq_items, mcq_gens)):
            gold = str(it["answer"]).strip().upper()
            pred_gen = parse_mcq_choice(ptxt)
            if pred_gen == gold:
                gen_correct += 1

            p_ids = htok.encode(mcq_prompts[idx_m], max_len=384, append_eos=False)
            opt_scores = []
            for oi, opt_txt in enumerate(it["options"][:4]):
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
    entry = {
        "model_tag": model_tag,
        "variant": variant,
        "dven_chrf_pp": dven_chrf,
        "dven_bleu": dven_bleu,
        "dven_loop_pct": dven_loop_pct,
        "mcq_logprob_acc_pct": round(100.0 * lp_correct / n_m, 2),
        "mcq_gen_acc_pct": round(100.0 * gen_correct / n_m, 2),
    }

    mat_p = Path("results/wp3_four_task_matrix.json")
    mat = json.loads(mat_p.read_text(encoding="utf-8")) if mat_p.exists() else {}
    mat[f"{model_tag}_{variant}"] = entry
    mat_p.write_text(json.dumps(mat, indent=2), encoding="utf-8")
    print(f"[{model_tag} {variant}] 4-Task Eval DONE:", json.dumps(entry))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, choices=["wp2_m5_sft", "four_task_eval"])
    parser.add_argument("--base-model-path", type=str, required=True)
    parser.add_argument("--model-tag", type=str, default="qwen3b")
    parser.add_argument("--variant", type=str, default="M5_stage2")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.task == "wp2_m5_sft":
        run_wp2_m5_sft(args.base_model_path)
    else:
        run_four_task_eval(args.base_model_path, args.model_tag, args.variant, batch_size=args.batch_size)


if __name__ == "__main__":
    main()

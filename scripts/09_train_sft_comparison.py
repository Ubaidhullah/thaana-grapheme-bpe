#!/usr/bin/env python3
"""
Paired Bilingual SFT Comparison (M0-SFT vs. M5-SFT) on Dhivehi-Adapt-Mix
for Qwen2.5-3B-Instruct and Gemma-2-2B-It, plus Zero-Shot 270M Community Baseline
(alakxender/gemma-3-270m-dhivehi-ctx), evaluated under:
  - Protocol A: Strict Unpenalized Greedy (rep_penalty=1.0, no_repeat_ngram_size=0)
  - Protocol B: Symmetric N-gram Blocked Greedy (rep_penalty=1.15, no_repeat_ngram_size=3)
"""
import argparse
import importlib.util
import json
import math
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Load shared helpers from 06_train_stage1_stage2.py without duplicating code
_SPEC = importlib.util.spec_from_file_location("wp3_base", str(Path(__file__).parent / "06_train_stage1_stage2.py"))
assert _SPEC and _SPEC.loader
wp3 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wp3)


def apply_repetition_and_ngram_constraints(
    logits: torch.Tensor,
    gen_seqs: List[List[int]],
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> torch.Tensor:
    """Apply symmetric HuggingFace-style repetition_penalty and no_repeat_ngram_size."""
    if repetition_penalty == 1.0 and no_repeat_ngram_size <= 0:
        return logits
    out = logits.clone()
    bs = out.size(0)
    for i in range(bs):
        seq = gen_seqs[i]
        if not seq:
            continue
        if repetition_penalty != 1.0:
            seen = torch.tensor(list(set(seq)), dtype=torch.long, device=out.device)
            vals = out[i, seen]
            out[i, seen] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
        if no_repeat_ngram_size > 0 and len(seq) >= no_repeat_ngram_size - 1:
            n = no_repeat_ngram_size
            prefix = tuple(seq[-(n - 1) :]) if n > 1 else ()
            banned: List[int] = []
            for j in range(len(seq) - n + 1):
                if tuple(seq[j : j + n - 1]) == prefix:
                    banned.append(seq[j + n - 1])
            if banned:
                out[i, torch.tensor(banned, dtype=torch.long, device=out.device)] = -float("inf")
    return out


def batched_greedy_generate_proto(
    model: nn.Module,
    encode_fn: Any,
    decode_fn: Any,
    pad_id: int,
    stop_ids: Set[int],
    prompts: List[str],
    device: torch.device,
    batch_size: int = 32,
    max_new_tokens: int = 128,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
) -> List[Tuple[str, List[int]]]:
    model.eval()
    results: List[Tuple[str, List[int]]] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc_list = [encode_fn(p) for p in batch_prompts]
            max_l = max(len(x) for x in enc_list)
            bs = len(enc_list)

            input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((bs, max_l), dtype=torch.long, device=device)
            for i, seq in enumerate(enc_list):
                input_ids[i, max_l - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                attn_mask[i, max_l - len(seq) :] = 1

            finished = torch.zeros(bs, dtype=torch.bool, device=device)
            gen_seqs: List[List[int]] = [[] for _ in range(bs)]
            past_kv = None
            cur_input = input_ids
            cur_mask = attn_mask

            for _ in range(max_new_tokens):
                try:
                    out = model(
                        input_ids=cur_input,
                        attention_mask=cur_mask,
                        past_key_values=past_kv,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                except TypeError:
                    out = model(
                        input_ids=cur_input,
                        attention_mask=cur_mask,
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                past_kv = out.past_key_values
                step_logits = apply_repetition_and_ngram_constraints(
                    out.logits[:, -1, :].float(),
                    gen_seqs,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                )
                next_toks = torch.argmax(step_logits, dim=-1)
                for i in range(bs):
                    if not finished[i]:
                        tid = int(next_toks[i].item())
                        if tid in stop_ids:
                            finished[i] = True
                        else:
                            gen_seqs[i].append(tid)
                if finished.all():
                    break
                cur_input = next_toks.unsqueeze(-1)
                cur_mask = torch.cat([cur_mask, (~finished).long().unsqueeze(-1)], dim=1)

            for seq in gen_seqs:
                results.append((decode_fn(seq), seq))
    return results


def compute_generation_pathologies(texts: List[str]) -> Dict[str, float]:
    total_fili, orphaned_fili = 0, 0
    fffd_items, indic_items = 0, 0
    for txt in texts:
        if "\ufffd" in txt:
            fffd_items += 1
        has_indic = False
        for idx, ch in enumerate(txt):
            cp = ord(ch)
            if 0x07A6 <= cp <= 0x07B0:
                total_fili += 1
                prev_cp = ord(txt[idx - 1]) if idx > 0 else 0
                if not ((0x0780 <= prev_cp <= 0x07A5) or prev_cp == 0x07B1):
                    orphaned_fili += 1
            elif (0x0600 <= cp <= 0x06FF) or (0x0900 <= cp <= 0x0DFF) or (0x4E00 <= cp <= 0x9FFF) or (0x0400 <= cp <= 0x04FF):
                has_indic = True
        if has_indic:
            indic_items += 1
    n = max(len(texts), 1)
    return {
        "u_fffd_pct": round(100.0 * fffd_items / n, 1),
        "foreign_indic_bleed_pct": round(100.0 * indic_items / n, 1),
        "orphaned_fili_pct": round(100.0 * orphaned_fili / max(total_fili, 1), 2),
    }


def evaluate_both_protocols(
    model: nn.Module,
    encode_fn: Any,
    decode_fn: Any,
    format_chat_fn: Any,
    pad_id: int,
    stop_ids: Set[int],
    total_vocab: int,
    trans_items: List[Dict[str, str]],
    qa_items: List[Dict[str, str]],
    device: torch.device,
    pred_prefix: Path,
    batch_size: int = 32,
) -> Dict[str, Any]:
    model.eval()
    total_nll, total_tokens, total_bytes = 0.0, 0, 0
    with torch.no_grad():
        for it in trans_items:
            dv = it["dv"]
            ids = encode_fn(dv, max_len=256, append_eos=True)
            if len(ids) < 3:
                continue
            t_ids = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=t_ids, use_cache=False)
            shift_logits = out.logits[:, :-1, :].contiguous().float()
            shift_labels = t_ids[:, 1:].contiguous()
            nll = F.cross_entropy(shift_logits.view(-1, total_vocab), shift_labels.view(-1), reduction="sum")
            total_nll += float(nll.item())
            total_tokens += shift_labels.numel()
            total_bytes += len(dv.encode("utf-8"))

    mean_nll = total_nll / max(total_tokens, 1)
    bpb = total_nll / max(total_bytes * math.log(2.0), 1e-6)

    trans_prompts = [format_chat_fn(f"Translate English to Dhivehi: {it['en']}") for it in trans_items]
    qa_prompts = [format_chat_fn(f"ލިޔުން: {it['context']}\nސުވާލު: {it['question']}") for it in qa_items]

    protocols = {
        "protocol_a_unpenalized": {"repetition_penalty": 1.0, "no_repeat_ngram_size": 0},
        "protocol_b_ngram_blocked": {"repetition_penalty": 1.15, "no_repeat_ngram_size": 3},
    }
    res: Dict[str, Any] = {
        "val_nll": round(mean_nll, 4),
        "bits_per_byte": round(bpb, 3),
    }

    pred_prefix.parent.mkdir(parents=True, exist_ok=True)
    for pname, pcfg in protocols.items():
        t_gens = batched_greedy_generate_proto(
            model, lambda s: encode_fn(s, max_len=384, append_eos=False), decode_fn,
            pad_id, stop_ids, trans_prompts, device, batch_size=batch_size, max_new_tokens=128, **pcfg
        )
        q_gens = batched_greedy_generate_proto(
            model, lambda s: encode_fn(s, max_len=384, append_eos=False), decode_fn,
            pad_id, stop_ids, qa_prompts, device, batch_size=batch_size, max_new_tokens=128, **pcfg
        )
        loop_flags, chrf_scores, norm_f1_scores = [], [], []
        tag = "protoA" if "protocol_a" in pname else "protoB"
        with open(f"{pred_prefix}_{tag}_trans.jsonl", "w", encoding="utf-8") as ft:
            for it, (ptxt, g_ids) in zip(trans_items, t_gens):
                lp = 1 if wp3.has_oscillation_loop(ptxt, g_ids) else 0
                sc = wp3.compute_chrf_pp(ptxt, it["dv"])
                loop_flags.append(lp)
                chrf_scores.append(sc)
                ft.write(json.dumps({
                    "id": it["id"], "en": it["en"], "target": it["dv"],
                    "prediction": ptxt, "loop": bool(lp), "chrf_pp": round(sc, 2),
                }, ensure_ascii=False) + "\n")
        with open(f"{pred_prefix}_{tag}_qa.jsonl", "w", encoding="utf-8") as fq:
            for it, (ptxt, g_ids) in zip(qa_items, q_gens):
                lp = 1 if wp3.has_oscillation_loop(ptxt, g_ids) else 0
                nf1 = wp3.compute_dhivehi_norm_f1(ptxt, it["answer"])
                loop_flags.append(lp)
                norm_f1_scores.append(nf1)
                fq.write(json.dumps({
                    "id": it["id"], "question": it["question"], "target": it["answer"],
                    "prediction": ptxt, "loop": bool(lp), "dhivehi_norm_f1": round(nf1, 2),
                }, ensure_ascii=False) + "\n")

        pathologies = compute_generation_pathologies([t for t, _ in t_gens] + [t for t, _ in q_gens])
        res[pname] = {
            "greedy_loop_rate_pct": round(100.0 * sum(loop_flags) / max(len(loop_flags), 1), 1),
            "en_dv_chrf_pp": round(sum(chrf_scores) / max(len(chrf_scores), 1), 2),
            "qa_dhivehi_norm_f1": round(sum(norm_f1_scores) / max(len(norm_f1_scores), 1), 2),
            **pathologies,
        }
    return res


def build_active_m0_grad_mask(
    base_tok: Any, orig_vocab: int, sft_rows: List[Dict[str, str]], device: torch.device, is_gemma: bool
) -> torch.Tensor:
    """Unmask active Dhivehi / byte / turn tokens for M0-SFT."""
    mask = wp3.build_unmasked_grad_mask(base_tok, orig_vocab, orig_vocab, device, is_gemma=is_gemma)
    for row in sft_rows[:4000]:
        for tid in base_tok.encode(row["response"], add_special_tokens=False):
            if 0 <= tid < orig_vocab:
                mask[tid] = 1.0
    for cp in range(0x0780, 0x07B2):
        for tid in base_tok.encode(chr(cp), add_special_tokens=False):
            if 0 <= tid < orig_vocab:
                mask[tid] = 1.0
    return mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired M0-SFT vs M5-SFT & 270M Community Baseline")
    parser.add_argument("--base-model-path", type=str, required=True)
    parser.add_argument("--model-tag", type=str, required=True, help="qwen3b | gemma2b | gemma3_270m")
    parser.add_argument("--mode", type=str, required=True, choices=["M0-SFT", "M2-SFT", "M5-SFT", "eval_only"])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--eval-trans-n", type=int, default=500)
    parser.add_argument("--eval-qa-n", type=int, default=500)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    args = parser.parse_args()

    logger = wp3.setup_logger(f"09_sft_{args.model_tag}_{args.mode}")
    wp3.set_deterministic_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_gemma2 = "gemma-2" in args.base_model_path.lower() or args.model_tag == "gemma2b"
    is_gemma3 = "gemma-3" in args.base_model_path.lower() or args.model_tag == "gemma3_270m"
    is_gemma = is_gemma2 or is_gemma3

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    base_tok = AutoTokenizer.from_pretrained(args.base_model_path, local_files_only=True)
    load_kwargs: Dict[str, Any] = {"local_files_only": True, "device_map": "auto"}
    if is_gemma2:
        load_kwargs["attn_implementation"] = "eager"
    if args.mode != "eval_only":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(args.base_model_path, **load_kwargs)
    if args.mode != "eval_only":
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    orig_vocab, hidden_dim = model.get_input_embeddings().weight.shape
    morph_tok_path = Path("results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json")
    pieces: List[str] = []
    num_new = 0

    if args.mode in ("M2-SFT", "M5-SFT"):
        init_name = "mean" if args.mode == "M2-SFT" else "focus_tokalign"
        s1_abl = "M2" if args.mode == "M2-SFT" else "M5"
        init_pt = Path("results/checkpoints") / f"{args.model_tag}_init_{init_name}/grafted_embeddings.pt"
        s1_pt = Path("results/checkpoints") / f"{args.model_tag}_{s1_abl}_stage1/grafted_stage1.pt"
        init_ckpt = torch.load(init_pt, map_location="cpu")
        s1_ckpt = torch.load(s1_pt, map_location="cpu")
        pieces = init_ckpt["pieces"]
        num_new = len(pieces)

        orig_in_data = model.get_input_embeddings().weight.data.clone()
        orig_out_data = model.get_output_embeddings().weight.data.clone()
        if is_gemma2 and getattr(model.config, "tie_word_embeddings", True):
            model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
            with torch.no_grad():
                model.get_input_embeddings().weight.data[:orig_vocab] = orig_in_data
                model.get_input_embeddings().weight.data[orig_vocab:] = s1_ckpt["in_emb"].to(
                    orig_in_data.device, dtype=orig_in_data.dtype
                )
            model.tie_weights()
        else:
            model.config.tie_word_embeddings = False
            model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
            new_lm_head = nn.Linear(hidden_dim, orig_vocab + num_new, bias=False, device=orig_out_data.device, dtype=torch.bfloat16)
            with torch.no_grad():
                model.get_input_embeddings().weight.data[:orig_vocab] = orig_in_data
                model.get_input_embeddings().weight.data[orig_vocab:] = s1_ckpt["in_emb"].to(
                    orig_in_data.device, dtype=orig_in_data.dtype
                )
                new_lm_head.weight.data[:orig_vocab] = orig_out_data.to(torch.bfloat16)
                new_lm_head.weight.data[orig_vocab:] = s1_ckpt["out_emb"].to(orig_out_data.device, dtype=torch.bfloat16)
            model.set_output_embeddings(new_lm_head)

    total_vocab = orig_vocab + num_new
    ablation_id = "M2" if args.mode == "M2-SFT" else ("M5" if args.mode == "M5-SFT" else "M0")
    htok = wp3.HybridGraftedTokenizer(
        base_tok, ablation_id, orig_vocab, pieces, morph_tok_path, is_llama=False, is_gemma=is_gemma
    )

    trans_items, qa_items = wp3.load_eval_benchmark(max_trans=args.eval_trans_n, max_qa=args.eval_qa_n)
    train_stats: Dict[str, Any] = {"steps_completed": 0, "sec_per_step": 0.0, "mean_seq_tokens": 0.0}

    if args.mode != "eval_only":
        mix_path = Path("data/processed/dhivehi_adapt_mix.jsonl")
        sft_rows = [json.loads(line) for line in open(mix_path, "r", encoding="utf-8") if line.strip()]
        for p in model.parameters():
            p.requires_grad = False

        in_mod = model.get_input_embeddings()
        out_mod = model.get_output_embeddings()
        in_mod.weight.data = in_mod.weight.data.to(torch.bfloat16)
        out_mod.weight.data = out_mod.weight.data.to(torch.bfloat16)
        out_mod.register_forward_pre_hook(lambda m, a: (a[0].to(out_mod.weight.dtype),) + a[1:])

        if args.mode in ("M2-SFT", "M5-SFT"):
            grad_mask = wp3.build_unmasked_grad_mask(base_tok, orig_vocab, total_vocab, in_mod.weight.device, is_gemma=is_gemma)
        else:
            grad_mask = build_active_m0_grad_mask(base_tok, orig_vocab, sft_rows, in_mod.weight.device, is_gemma=is_gemma)

        in_emb = in_mod.weight
        in_emb.requires_grad = True
        in_emb.register_hook(lambda grad: grad * grad_mask.to(grad.device, dtype=grad.dtype))
        out_emb = out_mod.weight
        if out_emb is not in_emb:
            out_emb.requires_grad = True
            out_emb.register_hook(lambda grad: grad * grad_mask.to(grad.device, dtype=grad.dtype))

        target_mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        n_lora = wp3.inject_lora_adapters(model, target_mods, r=16, alpha=32)
        logger.info("[%s %s] Injected %d LoRA adapters (r=16, alpha=32).", args.model_tag, args.mode, n_lora)

        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ("lora_" in n)]
        emb_params = [p for n, p in model.named_parameters() if p.requires_grad and ("lora_" not in n)]
        import bitsandbytes as bnb
        opt_groups = [
            {"params": emb_params, "lr": 1.0e-4, "eps": 1.0e-6, "weight_decay": 0.01},
            {"params": lora_params, "lr": 2.0e-4, "eps": 1.0e-6, "weight_decay": 0.01},
        ]
        optimizer = bnb.optim.PagedAdamW8bit(opt_groups)

        micro_bs = 4
        grad_accum = 8
        total_steps = args.steps
        warmup_ratio = min(0.25, 100.0 / max(total_steps, 1))
        total_tok_count, total_seq_count = 0, 0
        init_loss, final_loss = 0.0, 0.0

        t_start = time.time()
        model.train()
        sample_idx = 0
        for step in range(total_steps):
            lr_mult = wp3.get_lr_multiplier(step, total_steps, warmup_ratio=warmup_ratio)
            optimizer.param_groups[0]["lr"] = 1.0e-4 * lr_mult
            optimizer.param_groups[1]["lr"] = 2.0e-4 * lr_mult
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(grad_accum):
                b_ids, b_labels = [], []
                for _ in range(micro_bs):
                    row = sft_rows[sample_idx % len(sft_rows)]
                    sample_idx += 1
                    p_ids = htok.encode(htok.format_chat(row["prompt"]), max_len=384, append_eos=False)
                    r_ids = htok.encode(row["response"], max_len=256, append_eos=True)
                    full = (p_ids + r_ids)[:512]
                    lbl = ([-100] * len(p_ids) + full[len(p_ids) :])[:512]
                    if all(x == -100 for x in lbl):
                        lbl[-1] = full[-1]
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
                shift_logits = out.logits[:, :-1, :].contiguous().float()
                shift_labels = t_lbl[:, 1:].contiguous()
                loss = F.cross_entropy(shift_logits.view(-1, total_vocab), shift_labels.view(-1), ignore_index=-100)
                (loss / grad_accum).backward()
                step_loss += float(loss.item()) / grad_accum

            torch.nn.utils.clip_grad_norm_(lora_params + emb_params, 1.0)
            optimizer.step()
            if step == 0:
                init_loss = step_loss
            final_loss = step_loss
            if (step + 1) % 250 == 0 or step == total_steps - 1:
                el = time.time() - t_start
                logger.info("[%s %s] Step %d/%d -> loss=%.4f | %.2fs/step", args.model_tag, args.mode, step + 1, total_steps, step_loss, el / (step + 1))

        wall_sec = time.time() - t_start
        train_stats = {
            "steps_completed": total_steps,
            "initial_loss": round(init_loss, 4),
            "final_loss": round(final_loss, 4),
            "train_wall_sec": round(wall_sec, 1),
            "sec_per_step": round(wall_sec / max(total_steps, 1), 3),
            "mean_seq_tokens": round(total_tok_count / max(total_seq_count, 1), 2),
        }

    pred_prefix = Path("results/predictions") / f"sft_{args.model_tag}_{args.mode.replace('-', '_')}"
    eval_res = evaluate_both_protocols(
        model,
        htok.encode,
        htok.decode,
        htok.format_chat,
        htok.pad_id,
        htok.stop_ids,
        total_vocab,
        trans_items,
        qa_items,
        device,
        pred_prefix=pred_prefix,
        batch_size=args.eval_batch_size,
    )

    out_dir = Path("results/checkpoints") / f"sft_{args.model_tag}_{args.mode.replace('-', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode != "eval_only":
        if num_new > 0:
            torch.save({
                "in_emb": model.get_input_embeddings().weight.data[orig_vocab:].detach().cpu(),
                "out_emb": model.get_output_embeddings().weight.data[orig_vocab:].detach().cpu(),
            }, out_dir / "grafted_sft.pt")
        lora_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
        if lora_sd:
            torch.save(lora_sd, out_dir / "lora_adapters.pt")
    record = {"model_tag": args.model_tag, "mode": args.mode, **train_stats, **eval_res}
    (out_dir / "sft_metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    logger.info("[%s %s] DONE: %s", args.model_tag, args.mode, json.dumps(record))


if __name__ == "__main__":
    main()

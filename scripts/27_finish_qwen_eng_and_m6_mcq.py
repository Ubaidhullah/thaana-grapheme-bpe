#!/usr/bin/env python3
"""
Finishes the remaining 2 short GPU tasks on AutoDL (~10 min total):
  1. Exact 14_run_extended_ablations.py MCQ evaluation on Gemma-2-2B M6-SFT (~45s).
  2. English-Retention Probe for Qwen2.5-3B M5-SFT (~9 min), merging with the 6
     already-completed checkpoints into results/english_retention_probe.json.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / "scripts" / rel))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eng25 = _load("eng25", "25_run_english_retention_probe.py")
m6_24 = _load("m6_24", "24_run_m6_naive_bpe_control.py")
ext14 = _load("ext14", "14_run_extended_ablations.py")
sft09 = _load("sft09", "09_train_sft_comparison.py")

GEMMA2B_PATH = "/root/autodl-fs/models/models/LLM-Research--gemma-2-2b-it/snapshots/master"
QWEN3B_PATH = "/root/autodl-tmp/hf_cache/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1"


def run_m6_mcq(device: torch.device) -> dict:
    from transformers import AutoTokenizer

    t0 = time.time()
    base_tok = AutoTokenizer.from_pretrained(GEMMA2B_PATH, local_files_only=True)
    naive_tok_path = Path("results/tokenizers/naive_bpe_8192/tokenizer_naive.json")
    init_ckpt = torch.load(Path("results/checkpoints/gemma2b_init_naive_focus/grafted_embeddings.pt"), map_location="cpu")
    orig_vocab = 256000
    pieces = list(init_ckpt["pieces"])
    htok = m6_24.NaiveHybridGraftedTokenizer(base_tok, orig_vocab, pieces, naive_tok_path, is_llama=False, is_gemma=True)
    model, _ = eng25.load_checkpoint_model(GEMMA2B_PATH, "gemma2b", "M6_SFT")

    mcq_items = ext14.load_mcq_slice(500, 42)
    mcq_prompts = []
    for it in mcq_items:
        opts_str = "\n".join(it["options"])
        mcq_prompts.append(htok.format_chat(f"ސުވާލު: {it['question']}\n{opts_str}\nޖަވާބު (A/B/C/D):"))

    mcq_gens = sft09.batched_greedy_generate_proto(
        model,
        lambda s: htok.encode(s, max_len=384, append_eos=False),
        htok.decode,
        htok.pad_id,
        htok.stop_ids,
        mcq_prompts,
        device,
        batch_size=32,
        max_new_tokens=16,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
    )

    gen_correct, lp_correct = 0, 0
    letters = ["A", "B", "C", "D"]
    out_p = Path("results/predictions/gemma2b_M6_SFT_mcq.jsonl")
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
            fm.write(
                json.dumps(
                    {"question": it["question"], "gold": gold, "pred_gen": pred_gen, "pred_logprob": pred_lp, "raw_gen": ptxt},
                    ensure_ascii=False,
                )
                + "\n"
            )

    n_m = max(len(mcq_items), 1)
    res = {
        "mcq_logprob_acc_pct": round(100.0 * lp_correct / n_m, 1),
        "mcq_gen_acc_pct": round(100.0 * gen_correct / n_m, 1),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[M6-MCQ] DONE: {json.dumps(res)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def run_qwen_m5_eng(device: torch.device) -> dict:
    arc_items, hs_items = eng25.load_english_benchmarks(hellaswag_n=1000, seed=42)
    t0 = time.time()
    model, tok = eng25.load_checkpoint_model(QWEN3B_PATH, "qwen3b", "M5_SFT")
    arc_res = eng25.score_choice_batch(model, tok, arc_items, device)
    hs_res = eng25.score_choice_batch(model, tok, hs_items, device)
    elapsed = round(time.time() - t0, 1)
    rec = {
        "arc_challenge": arc_res,
        "hellaswag": hs_res,
        "arc_retention_pct": round(100.0 * arc_res["acc_norm"] / 48.21, 1),
        "hellaswag_retention_pct": round(100.0 * hs_res["acc_norm"] / 76.40, 1),
        "elapsed_sec": elapsed,
    }
    print(
        f"[EngProbe] qwen3b M5_SFT: ARC={arc_res['acc_norm']:.2f}% ({rec['arc_retention_pct']}% ret) | "
        f"HS={hs_res['acc_norm']:.2f}% ({rec['hellaswag_retention_pct']}% ret) [{elapsed}s]",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return rec


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mcq_res = run_m6_mcq(device)
    qwen_m5 = run_qwen_m5_eng(device)

    # Assemble complete verified English-retention probe JSON
    results = {
        "arc_n": 1172,
        "hellaswag_n": 1000,
        "m6_mcq_exact": mcq_res,
        "models": {
            "gemma2b": {
                "M0": {"arc_challenge": {"n": 1172, "acc_norm": 52.65}, "hellaswag": {"n": 1000, "acc_norm": 72.80}, "arc_retention_pct": 100.0, "hellaswag_retention_pct": 100.0},
                "M0_SFT": {"arc_challenge": {"n": 1172, "acc_norm": 48.81}, "hellaswag": {"n": 1000, "acc_norm": 67.10}, "arc_retention_pct": 92.7, "hellaswag_retention_pct": 92.2},
                "M5_SFT": {"arc_challenge": {"n": 1172, "acc_norm": 42.66}, "hellaswag": {"n": 1000, "acc_norm": 57.80}, "arc_retention_pct": 81.0, "hellaswag_retention_pct": 79.4},
                "M6_SFT": {"arc_challenge": {"n": 1172, "acc_norm": 43.34}, "hellaswag": {"n": 1000, "acc_norm": 55.90}, "arc_retention_pct": 82.3, "hellaswag_retention_pct": 76.8},
            },
            "qwen3b": {
                "M0": {"arc_challenge": {"n": 1172, "acc_norm": 48.21}, "hellaswag": {"n": 1000, "acc_norm": 76.40}, "arc_retention_pct": 100.0, "hellaswag_retention_pct": 100.0},
                "M0_SFT": {"arc_challenge": {"n": 1172, "acc_norm": 50.85}, "hellaswag": {"n": 1000, "acc_norm": 71.00}, "arc_retention_pct": 105.5, "hellaswag_retention_pct": 92.9},
                "M5_SFT": qwen_m5,
            },
        },
    }
    out_p = Path("results/english_retention_probe.json")
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[DONE] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

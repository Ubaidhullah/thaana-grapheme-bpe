#!/usr/bin/env python3
"""
Phase 1: Matched Naive Unconstrained BPE (+8,192) + FOCUS + Stage 1 + Bilingual SFT Control (M6-SFT).
Reuses exact helpers, seeds, corpora, optimizers, schedules, and evaluation slices from:
  - 04_train_thaana_grapheme_bpe.py
  - 05_focus_tokalign_init.py
  - 06_train_stage1_stage2.py
  - 09_train_sft_comparison.py
  - 14_run_extended_ablations.py
"""
import argparse
import importlib.util
import json
import math
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).parent


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, str(SCRIPTS_DIR / filename))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wp3 = _load_mod("wp3_06", "06_train_stage1_stage2.py")
sft09 = _load_mod("sft_09", "09_train_sft_comparison.py")
ext14 = _load_mod("ext_14", "14_run_extended_ablations.py")


class NaiveHybridGraftedTokenizer(wp3.HybridGraftedTokenizer):
    """Identical to HybridGraftedTokenizer, except uses raw NFC UTF-8 BPE (NO PUA bijection)."""

    def __init__(
        self,
        base_tok: Any,
        orig_vocab: int,
        pieces: List[str],
        naive_tok_path: Path,
        is_llama: bool = False,
        is_gemma: bool = False,
    ):
        super().__init__(
            base_tok=base_tok,
            ablation_id="M5",
            orig_vocab=orig_vocab,
            pieces=pieces,
            morph_tok_path=naive_tok_path,
            is_llama=is_llama,
            is_gemma=is_gemma,
        )
        # Identity encoder: NO PUA ligature binding
        self.encode_pua = lambda s: s


def train_or_load_naive_bpe(corpus_path: Path, save_dir: Path, vocab_size: int = 8192) -> Tuple[Path, List[str]]:
    tok_json = save_dir / "tokenizer_naive.json"
    if not tok_json.exists():
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        texts: List[str] = []
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                t = json.loads(line).get("text", "").strip()
                if t:
                    texts.append(unicodedata.normalize("NFC", t))
        tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
        tok.pre_tokenizer = pre_tokenizers.Metaspace()
        tok.decoder = decoders.Metaspace()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
        )
        tok.train_from_iterator(texts, trainer=trainer)
        save_dir.mkdir(parents=True, exist_ok=True)
        tok.save(str(tok_json))
        print(f"[NaiveBPE] Trained and saved {tok_json} over {len(texts)} clean docs (vocab={vocab_size})")

    tok_obj = json.loads(tok_json.read_text(encoding="utf-8"))
    vocab_dict = tok_obj.get("model", {}).get("vocab", {})
    ordered = [k for k, _ in sorted(vocab_dict.items(), key=lambda x: x[1])]
    pieces: List[str] = []
    for t in ordered:
        if t in ("<unk>", "<s>", "</s>", "<pad>"):
            continue
        dec = unicodedata.normalize("NFC", t.replace("▁", " "))
        if dec:
            pieces.append(dec)
    while len(pieces) < vocab_size:
        pieces.append(f" ދިވެހި_{len(pieces)}")
    return tok_json, pieces[:vocab_size]


def run_focus_init_naive(
    base_model_path: str,
    model_tag: str,
    naive_tok_path: Path,
    pieces: List[str],
    corpus_path: Path,
    sft_clean_path: Path,
    save_dir: Path,
    seed: int = 42,
) -> Path:
    out_pt = save_dir / "grafted_embeddings.pt"
    if out_pt.exists():
        print(f"[{model_tag} M6-init] Reusing existing {out_pt}")
        return out_pt

    wp3.set_deterministic_seed(seed)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tokenizers import Tokenizer

    is_gemma = "gemma" in model_tag.lower() or "gemma" in base_model_path.lower()
    base_tok = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
    load_kw: Dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": "auto", "local_files_only": True}
    if is_gemma:
        load_kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kw)

    src_in = model.get_input_embeddings().weight.data
    src_out = model.get_output_embeddings().weight.data if model.get_output_embeddings() is not None else src_in
    valid_vocab_len = min(len(base_tok), src_in.shape[0])
    base_in = src_in[:valid_vocab_len].float()
    base_out = src_out[:valid_vocab_len].float()

    mu_in = float(torch.norm(base_in, p=2, dim=-1).mean().item())
    mu_out = float(torch.norm(base_out, p=2, dim=-1).mean().item())

    thaana_base_ids: List[int] = []
    for cp in range(0x0780, 0x07B2):
        t_ids = base_tok.encode(chr(cp), add_special_tokens=False)
        if len(t_ids) == 1 and 0 <= t_ids[0] < valid_vocab_len:
            thaana_base_ids.append(t_ids[0])
    thaana_base_ids = sorted(set(thaana_base_ids))
    use_thaana_norm = is_gemma and len(thaana_base_ids) >= 20
    mu_in_target = float(torch.norm(base_in[thaana_base_ids], p=2, dim=-1).mean().item()) if use_thaana_norm else mu_in
    mu_out_target = float(torch.norm(base_out[thaana_base_ids], p=2, dim=-1).mean().item()) if use_thaana_norm else mu_out

    num_new = len(pieces)
    dim = base_in.shape[1]
    const_in = torch.zeros((num_new, dim), dtype=torch.float32, device=src_in.device)
    fallback_id = (base_tok.encode(" ", add_special_tokens=False) or [0])[0]
    for i, piece in enumerate(pieces):
        c_ids = base_tok.encode(piece.strip() or piece, add_special_tokens=False) or [fallback_id]
        const_in[i] = base_in[torch.tensor(c_ids, device=src_in.device)].mean(dim=0)

    anchor_slice = base_in[4000 : 4000 + num_new] if valid_vocab_len >= 4000 + num_new else base_in[:num_new]
    dispersed_anchors = F.normalize(anchor_slice, p=2, dim=-1)
    if use_thaana_norm:
        base_morph_in = F.normalize(0.55 * F.normalize(const_in, p=2, dim=-1) + 0.45 * dispersed_anchors, p=2, dim=-1) * mu_in_target
    else:
        base_morph_in = F.normalize(0.35 * F.normalize(const_in, p=2, dim=-1) + 0.65 * dispersed_anchors, p=2, dim=-1) * mu_in_target

    # Collect TokAlign/FOCUS empirical final-layer hidden-state prototypes (exact match to 05_focus_tokalign_init.py)
    naive_tok = Tokenizer.from_file(str(naive_tok_path))
    piece_to_idx = {p: i for i, p in enumerate(pieces)}
    for i, p in enumerate(pieces):
        piece_to_idx[p.strip()] = i

    orig_v = model.get_input_embeddings().weight.shape[0]
    device = model.get_input_embeddings().weight.device
    orig_emb_weight = model.get_input_embeddings().weight.data.clone()
    model.resize_token_embeddings(orig_v + num_new, mean_resizing=False)
    with torch.no_grad():
        model.get_input_embeddings().weight.data[:orig_v] = orig_emb_weight
        model.get_input_embeddings().weight.data[orig_v:] = base_morph_in.to(device, dtype=orig_emb_weight.dtype)

    texts: List[str] = []
    if sft_clean_path.exists():
        with open(sft_clean_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= 150:
                    break
                resp = json.loads(line).get("response", "").strip()
                if len(resp) >= 15:
                    texts.append(resp)
    if corpus_path.exists():
        with open(corpus_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= 200:
                    break
                t = json.loads(line).get("text", "").strip()
                if len(t) >= 60:
                    texts.append(t[:320])

    proto = torch.zeros((num_new, dim), dtype=torch.float32, device=device)
    counts = torch.zeros((num_new, 1), dtype=torch.float32, device=device)
    h_sample_list: List[torch.Tensor] = []
    eos_id = getattr(base_tok, "eos_token_id", None) or 0
    model.eval()
    with torch.no_grad():
        for doc_idx, txt in enumerate(texts):
            ids: List[int] = []
            last = 0
            for m in wp3.THAANA_SPAN_RE.finditer(txt):
                if m.start() > last:
                    ids.extend(base_tok.encode(txt[last : m.start()], add_special_tokens=False))
                span = m.group(0)
                if span in piece_to_idx:
                    ids.append(orig_v + piece_to_idx[span])
                else:
                    for sub_id in naive_tok.encode(span).ids:
                        if 4 <= sub_id < num_new + 4:
                            ids.append(orig_v + min(sub_id - 4, num_new - 1))
                last = m.end()
            if len(ids) < 4:
                continue
            ids = ids[:255] + [eos_id]
            t_ids = torch.tensor([ids], dtype=torch.long, device=device)
            backbone = getattr(model, "model", model)
            out = backbone(input_ids=t_ids)
            h_last = out.last_hidden_state[0, :-1].float()
            if doc_idx < 24:
                h_sample_list.append(h_last)
            h_unit = F.normalize(h_last, p=2, dim=-1)
            tgt = t_ids[0, 1:] - orig_v
            valid = (tgt >= 0) & (tgt < num_new)
            if valid.any():
                proto.index_add_(0, tgt[valid], h_unit[valid])
                counts.index_add_(0, tgt[valid], torch.ones((int(valid.sum().item()), 1), dtype=torch.float32, device=device))

    h_mat = torch.cat(h_sample_list, dim=0) if h_sample_list else torch.randn((32, dim), device=device)
    _, _, vt_h = torch.linalg.svd(h_mat, full_matrices=False)
    v_subspace = vt_h[: min(48, vt_h.shape[0])]
    global_h = F.normalize(h_mat.mean(dim=0, keepdim=True), p=2, dim=-1)
    has_obs = counts.squeeze(-1) > 0
    proto_unit = torch.zeros_like(proto)
    if has_obs.any():
        proto_unit[has_obs] = F.normalize(proto[has_obs], p=2, dim=-1)
        proto_centered = proto_unit - (proto_unit @ global_h.T) * global_h
        proto_centered[has_obs] = F.normalize(proto_centered[has_obs], p=2, dim=-1)
    else:
        proto_centered = proto_unit
    freq_w = torch.log1p(counts.squeeze(-1))
    if freq_w.max() > 0:
        freq_w = freq_w / freq_w.max()

    orth_anchors = F.normalize(dispersed_anchors - (dispersed_anchors @ v_subspace.T) @ v_subspace, p=2, dim=-1)
    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((num_new, dim), generator=gen, device=device)
    noise = F.normalize(noise - (noise @ v_subspace.T) @ v_subspace, p=2, dim=-1)
    has_p = (proto_centered.norm(dim=-1) > 0).float().unsqueeze(-1)
    p_clean = has_p * proto_centered + (1.0 - has_p) * noise
    dir_out = 0.97 * orth_anchors + 0.09 * p_clean + (0.038 + 0.058 * freq_w.unsqueeze(-1)) * global_h
    new_out = F.normalize(dir_out, p=2, dim=-1) * mu_out_target

    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"new_in_rows": base_morph_in.cpu(), "new_out_rows": new_out.cpu(), "pieces": pieces}, out_pt)
    del model
    torch.cuda.empty_cache()
    print(f"[{model_tag} M6-init] Saved FOCUS init -> {out_pt}")
    return out_pt


def run_stage1_naive(
    base_model_path: str,
    model_tag: str,
    naive_tok_path: Path,
    init_pt: Path,
    corpus_path: Path,
    sft_clean_path: Path,
    save_dir: Path,
    stage1_steps: int = 1500,
    seed: int = 42,
) -> Path:
    out_pt = save_dir / "grafted_stage1.pt"
    if out_pt.exists():
        print(f"[{model_tag} M6-stage1] Reusing existing {out_pt}")
        return out_pt

    wp3.set_deterministic_seed(seed)
    device = torch.device("cuda")
    is_gemma = "gemma" in model_tag.lower() or "gemma" in base_model_path.lower()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_tok = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
    load_kw: Dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": "auto", "local_files_only": True}
    if is_gemma:
        load_kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kw)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    orig_vocab, hidden_dim = model.get_input_embeddings().weight.shape
    ckpt = torch.load(init_pt, map_location="cpu")
    pieces = ckpt["pieces"]
    num_new = len(pieces)
    new_in = ckpt["new_in_rows"]
    new_out = ckpt["new_out_rows"]

    orig_in_data = model.get_input_embeddings().weight.data.clone()
    orig_out_data = model.get_output_embeddings().weight.data.clone()
    if is_gemma and getattr(model.config, "tie_word_embeddings", True):
        model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
        with torch.no_grad():
            model.get_input_embeddings().weight.data[:orig_vocab] = orig_in_data
            model.get_input_embeddings().weight.data[orig_vocab:] = new_in.to(orig_in_data.device, dtype=orig_in_data.dtype)
        model.tie_weights()
    else:
        model.config.tie_word_embeddings = False
        model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
        new_lm_head = nn.Linear(hidden_dim, orig_vocab + num_new, bias=False, device=orig_out_data.device, dtype=torch.bfloat16)
        with torch.no_grad():
            model.get_input_embeddings().weight.data[:orig_vocab] = orig_in_data
            model.get_input_embeddings().weight.data[orig_vocab:] = new_in.to(orig_in_data.device, dtype=orig_in_data.dtype)
            new_lm_head.weight.data[:orig_vocab] = orig_out_data.to(torch.bfloat16)
            new_lm_head.weight.data[orig_vocab:] = new_out.to(orig_out_data.device, dtype=torch.bfloat16)
        model.set_output_embeddings(new_lm_head)

    total_vocab = orig_vocab + num_new
    htok = NaiveHybridGraftedTokenizer(base_tok, orig_vocab, pieces, naive_tok_path, is_llama=False, is_gemma=is_gemma)
    stage1_texts, _ = wp3.load_stage1_and_stage2_datasets(
        corpus_path, sft_clean_path, htok, n_stage1=stage1_steps * 4, n_stage2=4000
    )

    for p in model.parameters():
        p.requires_grad = False
    in_mod = model.get_input_embeddings()
    out_mod = model.get_output_embeddings()
    in_mod.weight.data = in_mod.weight.data.to(torch.bfloat16)
    out_mod.weight.data = out_mod.weight.data.to(torch.bfloat16)
    out_mod.register_forward_pre_hook(lambda m, a: (a[0].to(out_mod.weight.dtype),) + a[1:])

    grad_mask = wp3.build_unmasked_grad_mask(base_tok, orig_vocab, total_vocab, in_mod.weight.device, is_gemma=is_gemma)
    in_emb = in_mod.weight
    in_emb.requires_grad = True
    in_emb.register_hook(lambda grad: grad * grad_mask.to(grad.device, dtype=grad.dtype))
    out_emb = out_mod.weight
    if out_emb is not in_emb:
        out_emb.requires_grad = True
        out_emb.register_hook(lambda grad: grad * grad_mask.to(grad.device, dtype=grad.dtype))

    emb_params = [p for p in model.parameters() if p.requires_grad]
    import bitsandbytes as bnb
    optimizer = bnb.optim.PagedAdamW8bit(emb_params, lr=5e-5, weight_decay=0.01, eps=1e-6)

    t0 = time.time()
    model.train()
    micro_bs, grad_accum = 2, 2
    init_loss, final_loss = 0.0, 0.0
    sample_idx = 0
    for step in range(stage1_steps):
        lr_mult = wp3.get_lr_multiplier(step, stage1_steps, warmup_ratio=0.10)
        optimizer.param_groups[0]["lr"] = 5e-5 * lr_mult
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_seqs = [
                htok.encode(stage1_texts[(sample_idx + b) % len(stage1_texts)], max_len=256, append_eos=True)
                for b in range(micro_bs)
            ]
            sample_idx += micro_bs
            max_l = max(len(x) for x in batch_seqs)
            t_in = torch.full((micro_bs, max_l), htok.pad_id, dtype=torch.long, device=device)
            t_lbl = torch.full((micro_bs, max_l), -100, dtype=torch.long, device=device)
            t_msk = torch.zeros((micro_bs, max_l), dtype=torch.long, device=device)
            for bi, seq in enumerate(batch_seqs):
                t_in[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                t_lbl[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                t_msk[bi, : len(seq)] = 1
            out = model(input_ids=t_in, attention_mask=t_msk, use_cache=False)
            loss = F.cross_entropy(
                out.logits[:, :-1, :].contiguous().float().view(-1, total_vocab),
                t_lbl[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )
            (loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(emb_params, 1.0)
        optimizer.step()
        lv = step_loss
        if step == 0:
            init_loss = lv
        final_loss = lv
        if (step + 1) % 300 == 0 or step == stage1_steps - 1:
            print(f"[{model_tag} M6-stage1] Step {step+1}/{stage1_steps} loss={lv:.4f} ({time.time()-t0:.1f}s)", flush=True)

    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "in_emb": model.get_input_embeddings().weight.data[orig_vocab:].detach().cpu(),
        "out_emb": model.get_output_embeddings().weight.data[orig_vocab:].detach().cpu(),
    }, out_pt)
    (save_dir / "training_metrics.json").write_text(json.dumps({
        "model_tag": model_tag, "ablation_id": "M6", "stage": 1,
        "steps": stage1_steps, "initial_loss": round(init_loss, 4), "final_loss": round(final_loss, 4),
        "wall_sec": round(time.time() - t0, 1),
    }, indent=2))
    del model
    torch.cuda.empty_cache()
    return out_pt


def run_sft_and_4task_eval_naive(
    base_model_path: str,
    model_tag: str,
    naive_tok_path: Path,
    init_pt: Path,
    s1_pt: Path,
    steps: int = 1500,
    eval_batch_size: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    wp3.set_deterministic_seed(seed)
    device = torch.device("cuda")
    is_gemma = "gemma" in model_tag.lower() or "gemma" in base_model_path.lower()
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base_tok = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
    load_kw: Dict[str, Any] = {
        "local_files_only": True,
        "device_map": "auto",
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
    }
    if is_gemma:
        load_kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kw)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    orig_vocab, hidden_dim = model.get_input_embeddings().weight.shape
    init_ckpt = torch.load(init_pt, map_location="cpu")
    s1_ckpt = torch.load(s1_pt, map_location="cpu")
    pieces = init_ckpt["pieces"]
    num_new = len(pieces)

    orig_in_data = model.get_input_embeddings().weight.data.clone()
    orig_out_data = model.get_output_embeddings().weight.data.clone()
    if is_gemma and getattr(model.config, "tie_word_embeddings", True):
        model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
        with torch.no_grad():
            model.get_input_embeddings().weight.data[:orig_vocab] = orig_in_data
            model.get_input_embeddings().weight.data[orig_vocab:] = s1_ckpt["in_emb"].to(orig_in_data.device, dtype=orig_in_data.dtype)
        model.tie_weights()
    else:
        model.config.tie_word_embeddings = False
        model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
        new_lm_head = nn.Linear(hidden_dim, orig_vocab + num_new, bias=False, device=orig_out_data.device, dtype=torch.bfloat16)
        with torch.no_grad():
            model.get_input_embeddings().weight.data[:orig_vocab] = orig_in_data
            model.get_input_embeddings().weight.data[orig_vocab:] = s1_ckpt["in_emb"].to(orig_in_data.device, dtype=orig_in_data.dtype)
            new_lm_head.weight.data[:orig_vocab] = orig_out_data.to(torch.bfloat16)
            new_lm_head.weight.data[orig_vocab:] = s1_ckpt["out_emb"].to(orig_out_data.device, dtype=torch.bfloat16)
        model.set_output_embeddings(new_lm_head)

    total_vocab = orig_vocab + num_new
    htok = NaiveHybridGraftedTokenizer(base_tok, orig_vocab, pieces, naive_tok_path, is_llama=False, is_gemma=is_gemma)

    # Exact SFT loop from 09_train_sft_comparison.py
    mix_path = Path("data/processed/dhivehi_adapt_mix.jsonl")
    sft_rows = [json.loads(line) for line in open(mix_path, "r", encoding="utf-8") if line.strip()]
    for p in model.parameters():
        p.requires_grad = False

    in_mod = model.get_input_embeddings()
    out_mod = model.get_output_embeddings()
    in_mod.weight.data = in_mod.weight.data.to(torch.bfloat16)
    out_mod.weight.data = out_mod.weight.data.to(torch.bfloat16)
    out_mod.register_forward_pre_hook(lambda m, a: (a[0].to(out_mod.weight.dtype),) + a[1:])

    grad_mask = wp3.build_unmasked_grad_mask(base_tok, orig_vocab, total_vocab, in_mod.weight.device, is_gemma=is_gemma)
    in_emb = in_mod.weight
    in_emb.requires_grad = True
    in_emb.register_hook(lambda grad: grad * grad_mask.to(grad.device, dtype=grad.dtype))
    out_emb = out_mod.weight
    if out_emb is not in_emb:
        out_emb.requires_grad = True
        out_emb.register_hook(lambda grad: grad * grad_mask.to(grad.device, dtype=grad.dtype))

    target_mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    n_lora = wp3.inject_lora_adapters(model, target_mods, r=16, alpha=32)
    unmasked_rows = int(grad_mask.sum().item())
    print(f"[{model_tag} M6-SFT] Injected {n_lora} LoRA adapters; unmasked embedding rows={unmasked_rows}/{total_vocab} (new={num_new} + stop/punct)", flush=True)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ("lora_" in n)]
    emb_params = [p for n, p in model.named_parameters() if p.requires_grad and ("lora_" not in n)]
    import bitsandbytes as bnb
    optimizer = bnb.optim.PagedAdamW8bit([
        {"params": emb_params, "lr": 1.0e-4, "eps": 1.0e-6, "weight_decay": 0.01},
        {"params": lora_params, "lr": 2.0e-4, "eps": 1.0e-6, "weight_decay": 0.01},
    ])

    micro_bs, grad_accum = 4, 8
    warmup_ratio = min(0.25, 100.0 / max(steps, 1))
    total_tok_count, total_seq_count = 0, 0
    init_loss, final_loss = 0.0, 0.0
    t_start = time.time()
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
            loss = F.cross_entropy(
                out.logits[:, :-1, :].contiguous().float().view(-1, total_vocab),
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
            el = time.time() - t_start
            print(f"[{model_tag} M6-SFT] Step {step+1}/{steps} loss={step_loss:.4f} | {el/(step+1):.2f}s/step", flush=True)

    wall_sec = time.time() - t_start
    train_stats = {
        "steps_completed": steps,
        "initial_loss": round(init_loss, 4),
        "final_loss": round(final_loss, 4),
        "train_wall_sec": round(wall_sec, 1),
        "sec_per_step": round(wall_sec / max(steps, 1), 3),
        "mean_seq_tokens": round(total_tok_count / max(total_seq_count, 1), 2),
        "unmasked_embedding_rows": unmasked_rows,
        "total_vocab": total_vocab,
    }

    # Save checkpoint immediately
    out_dir = Path("results/checkpoints") / f"sft_{model_tag}_M6_SFT"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "in_emb": model.get_input_embeddings().weight.data[orig_vocab:].detach().cpu(),
        "out_emb": model.get_output_embeddings().weight.data[orig_vocab:].detach().cpu(),
    }, out_dir / "grafted_sft.pt")
    lora_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
    torch.save(lora_sd, out_dir / "lora_adapters.pt")

    # 1. Protocol A & B evaluation on 500 MT + 500 QA
    trans_items, qa_items = wp3.load_eval_benchmark(max_trans=500, max_qa=500)
    pred_prefix = Path("results/predictions") / f"sft_{model_tag}_M6_SFT"
    eval_res = sft09.evaluate_both_protocols(
        model, htok.encode, htok.decode, htok.format_chat,
        htok.pad_id, htok.stop_ids, total_vocab,
        trans_items, qa_items, device, pred_prefix=pred_prefix, batch_size=eval_batch_size,
    )

    # 2. Reverse DV->EN (N=500, seed=42) & MCQ (N=500, seed=42) matching 14_run_extended_ablations.py
    dven_items = ext14.load_dven_slice(n=500, seed=42)
    dven_prompts = [htok.format_chat(f"Translate the following Dhivehi text into English.\nDhivehi: {it['dv']}") for it in dven_items]
    dven_gens = sft09.batched_greedy_generate_proto(
        model, lambda s: htok.encode(s, max_len=384, append_eos=False), htok.decode,
        htok.pad_id, htok.stop_ids, dven_prompts, device, batch_size=eval_batch_size, max_new_tokens=128,
        repetition_penalty=1.0, no_repeat_ngram_size=0,
    )
    dven_preds, dven_refs, dven_loops = [], [], 0
    with open(f"results/predictions/{model_tag}_M6_SFT_dven.jsonl", "w", encoding="utf-8") as fd:
        for it, (ptxt, g_ids) in zip(dven_items, dven_gens):
            lp = wp3.has_oscillation_loop(ptxt, g_ids)
            if lp:
                dven_loops += 1
            dven_preds.append(ptxt)
            dven_refs.append(it["en"])
            fd.write(json.dumps({"id": it["id"], "dv": it["dv"], "en": it["en"], "prediction": ptxt, "loop": lp}, ensure_ascii=False) + "\n")
    dven_chrfpp = float(ext14.CHRF_METRIC.corpus_score(dven_preds, [dven_refs]).score)
    dven_bleu = float(ext14.BLEU_METRIC.corpus_score(dven_preds, [dven_refs]).score)

    mcq_items = ext14.load_mcq_slice(n=500, seed=42)
    letters = ["A", "B", "C", "D"]
    mcq_lp_correct = 0
    mcq_prompts = []
    for it in mcq_items:
        opts = it["options"]
        opt_str = "\n".join(f"{letters[j]}. {opts[j]}" for j in range(min(4, len(opts))))
        p_txt = htok.format_chat(f"Read the question and choose the correct option (A, B, C, or D).\nQuestion: {it['question']}\n{opt_str}\nAnswer:")
        mcq_prompts.append(p_txt)
        p_ids = htok.encode(p_txt, max_len=384, append_eos=False)
        best_l, best_sc = "A", -1e9
        with torch.no_grad():
            t_p = torch.tensor([p_ids], dtype=torch.long, device=device)
            out = model(input_ids=t_p, use_cache=False)
            logp = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
            for ltr in letters:
                c_ids = base_tok.encode(ltr, add_special_tokens=False)
                sc = float(logp[c_ids[0]].item()) if c_ids else -1e9
                if sc > best_sc:
                    best_sc, best_l = sc, ltr
        gold = str(it.get("answer_letter", it.get("answer", "A"))).strip().upper()
        if best_l == gold:
            mcq_lp_correct += 1

    mcq_gens = sft09.batched_greedy_generate_proto(
        model, lambda s: htok.encode(s, max_len=384, append_eos=False), htok.decode,
        htok.pad_id, htok.stop_ids, mcq_prompts, device, batch_size=eval_batch_size, max_new_tokens=16,
        repetition_penalty=1.0, no_repeat_ngram_size=0,
    )
    mcq_gen_correct = 0
    with open(f"results/predictions/{model_tag}_M6_SFT_mcq.jsonl", "w", encoding="utf-8") as fm:
        for it, (ptxt, _) in zip(mcq_items, mcq_gens):
            pred_l = ext14.parse_mcq_choice(ptxt)
            gold = str(it.get("answer_letter", it.get("answer", "A"))).strip().upper()
            ok = (pred_l == gold)
            if ok:
                mcq_gen_correct += 1
            fm.write(json.dumps({"id": it.get("id", ""), "gold": gold, "pred_letter": pred_l, "raw": ptxt, "correct": ok}, ensure_ascii=False) + "\n")

    four_task = {
        "dv_en_chrf_pp": round(dven_chrfpp, 2),
        "dv_en_bleu": round(dven_bleu, 2),
        "dv_en_loop_pct": round(100.0 * dven_loops / max(len(dven_items), 1), 1),
        "mcq_logprob_acc": round(100.0 * mcq_lp_correct / max(len(mcq_items), 1), 1),
        "mcq_gen_acc": round(100.0 * mcq_gen_correct / max(len(mcq_items), 1), 1),
    }

    record = {"model_tag": model_tag, "mode": "M6-SFT", **train_stats, **eval_res, **four_task}
    (out_dir / "sft_metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[{model_tag} M6-SFT] COMPLETE: {json.dumps(record)}", flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model-path", type=str, required=True)
    parser.add_argument("--model-tag", type=str, required=True)
    parser.add_argument("--stage1-steps", type=int, default=1500)
    parser.add_argument("--sft-steps", type=int, default=1500)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    args = parser.parse_args()

    corpus_path = Path("data/processed/dhivehi_clean_pretrain.jsonl")
    sft_clean_path = Path("data/processed/dhivehi_clean_sft_pairs.jsonl")
    tok_dir = Path("results/tokenizers/naive_bpe_8192")
    naive_tok_path, pieces = train_or_load_naive_bpe(corpus_path, tok_dir, vocab_size=8192)

    init_dir = Path("results/checkpoints") / f"{args.model_tag}_init_naive_focus"
    init_pt = run_focus_init_naive(
        args.base_model_path, args.model_tag, naive_tok_path, pieces, corpus_path, sft_clean_path, init_dir
    )
    s1_dir = Path("results/checkpoints") / f"{args.model_tag}_M6_stage1"
    s1_pt = run_stage1_naive(
        args.base_model_path, args.model_tag, naive_tok_path, init_pt, corpus_path, sft_clean_path, s1_dir,
        stage1_steps=args.stage1_steps,
    )
    run_sft_and_4task_eval_naive(
        args.base_model_path, args.model_tag, naive_tok_path, init_pt, s1_pt,
        steps=args.sft_steps, eval_batch_size=args.eval_batch_size,
    )


if __name__ == "__main__":
    main()

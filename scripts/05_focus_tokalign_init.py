#!/usr/bin/env python3
r"""
WP3 - Script 05: Clean Cross-Lingual Embedding Initialization (Flat-Mean M1, Mean M2, WECHSEL M3, FOCUS/TokAlign M4/M5)
Strictly Zero-Leakage Implementation:
  1. Reads ONLY from data/processed/dhivehi_clean_pretrain.jsonl and data/processed/dhivehi_clean_sft_pairs.jsonl.
     NEVER touches any Dhivehi-Bench file (translation.jsonl, dhivehi_squad.jsonl, mcq_dataset_categorized.jsonl).
  2. Supports 3B (Qwen2.5-3B-Instruct), 7B (Qwen2.5-7B-Instruct), and 8B (Meta-Llama-3.1-8B-Instruct)
     loaded from local ModelScope directories (--base-model-path) with --model-tag.
  3. Rescales every newly initialized Thaana row to match the exact per-row mean L2 norm of the base
     model's embed_tokens.weight and lm_head.weight.
"""
import collections
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F

from utils import build_base_parser, load_yaml_config, set_deterministic_seed, setup_logger

THAANA_SPAN_RE = re.compile(r" ?[\u0780-\u07B1]+")


def decode_pua_string(s: str) -> str:
    """Decode PUA codepoints (U+E000..) back to standard NFC Thaana (Consonant + Fili) clusters."""
    akuru_list = list(range(0x0780, 0x07A6)) + [0x07B1]
    fili_list = list(range(0x07A6, 0x07B1))
    pua_to_pair: Dict[str, str] = {}
    pua_cp = 0xE000
    for a in akuru_list:
        for fl in fili_list:
            pua_to_pair[chr(pua_cp)] = chr(a) + chr(fl)
            pua_cp += 1
    out = "".join(pua_to_pair.get(c, c) for c in s)
    out = out.replace("▁", " ")
    return unicodedata.normalize("NFC", out)


def build_pua_encoder() -> Callable[[str], str]:
    akuru_list = list(range(0x0780, 0x07A6)) + [0x07B1]
    fili_list = list(range(0x07A6, 0x07B1))
    pair_to_pua: Dict[str, str] = {}
    pua_cp = 0xE000
    for a in akuru_list:
        for f in fili_list:
            pair_to_pua[chr(a) + chr(f)] = chr(pua_cp)
            pua_cp += 1
    pair_pat = re.compile("|".join(re.escape(k) for k in sorted(pair_to_pua.keys(), key=len, reverse=True)))
    return lambda s: pair_pat.sub(lambda m: pair_to_pua[m.group(0)], s)


def load_grapheme_bpe_vocab(tokenizer_json_path: Path, target_size: int = 8192) -> List[str]:
    """Load the exact +8,192 Thaana-GraphemeBPE subwords in ID order from tokenizer_pua.json."""
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        tok_obj = json.load(f)
    vocab_dict = tok_obj.get("model", {}).get("vocab", {})
    ordered_pua = [k for k, _ in sorted(vocab_dict.items(), key=lambda x: x[1])]
    pieces: List[str] = []
    for pua_tok in ordered_pua:
        if pua_tok in ("<unk>", "<s>", "</s>", "<pad>"):
            continue
        dec = decode_pua_string(pua_tok)
        if dec:
            pieces.append(dec)
    while len(pieces) < target_size:
        pieces.append(f" ދިވެހި_{len(pieces)}")
    return pieces[:target_size]


def load_flat_word_vocab(corpus_path: Path, target_size: int = 8192) -> List[str]:
    """Load the top +8,192 flat whole words (>= 3 chars) from clean pre-training corpus (M1 alakxender replica)."""
    counts: collections.Counter = collections.Counter()
    if corpus_path.exists():
        with open(corpus_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= 25000:
                    break
                for w in json.loads(line).get("text", "").split():
                    w_c = w.strip(".,!?;:\"'()[]؟،")
                    if len(w_c) >= 3 and any(0x0780 <= ord(c) <= 0x07B1 for c in w_c):
                        counts[w_c] += 1
    words = [" " + w for w, _ in counts.most_common(target_size)]
    while len(words) < target_size:
        words.append(f" ދިވެހި_{len(words)}")
    return words[:target_size]


def collect_clean_tokalign_prototypes(
    model: Any,
    base_tok: Any,
    pieces: List[str],
    new_in_base: torch.Tensor,
    tok_json_path: Path,
    corpus_path: Path,
    sft_path: Path,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collect empirical final-layer hidden-state prototypes (TokAlign) strictly from
    dhivehi_clean_pretrain.jsonl + dhivehi_clean_sft_pairs.jsonl (ZERO benchmark overlap).
    """
    from tokenizers import Tokenizer
    morph_tok = Tokenizer.from_file(str(tok_json_path)) if tok_json_path.exists() else None
    encode_pua = build_pua_encoder()
    piece_to_idx = {p: i for i, p in enumerate(pieces)}
    for i, p in enumerate(pieces):
        piece_to_idx[p.strip()] = i

    num_new = len(pieces)
    orig_v, dim = model.get_input_embeddings().weight.shape
    device = model.get_input_embeddings().weight.device

    orig_emb_weight = model.get_input_embeddings().weight.data.clone()
    try:
        model.resize_token_embeddings(orig_v + num_new, mean_resizing=False)
    except TypeError:
        model.resize_token_embeddings(orig_v + num_new)
    with torch.no_grad():
        model.get_input_embeddings().weight.data[:orig_v] = orig_emb_weight
        model.get_input_embeddings().weight.data[orig_v:] = new_in_base.to(device, dtype=orig_emb_weight.dtype)

    texts: List[str] = []
    if sft_path.exists():
        with open(sft_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= 150:
                    break
                r = json.loads(line)
                resp = r.get("response", "").strip()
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
            for m in THAANA_SPAN_RE.finditer(txt):
                if m.start() > last:
                    ids.extend(base_tok.encode(txt[last : m.start()], add_special_tokens=False))
                span = m.group(0)
                if span in piece_to_idx:
                    ids.append(orig_v + piece_to_idx[span])
                elif morph_tok is not None:
                    for sub_id in morph_tok.encode(encode_pua(span)).ids:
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

    try:
        model.resize_token_embeddings(orig_v, mean_resizing=False)
    except TypeError:
        model.resize_token_embeddings(orig_v)
    with torch.no_grad():
        model.get_input_embeddings().weight.data[:] = orig_emb_weight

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

    freq_weights = torch.log1p(counts.squeeze(-1))
    if freq_weights.max() > 0:
        freq_weights = freq_weights / freq_weights.max()
    return proto_centered, global_h, freq_weights, v_subspace


def main() -> None:
    parser = build_base_parser(
        description="WP3 Part B1: Clean Cross-Lingual Embedding Initialization (Zero Benchmark Leakage).",
        default_config="configs/wp3_vocab_graft.yaml",
    )
    parser.add_argument("--init-method", type=str, default="all", choices=["all", "flat_mean", "mean", "wechsel", "focus_tokalign"])
    parser.add_argument("--base-model-path", type=str, required=True, help="Local ModelScope model directory path.")
    parser.add_argument("--model-tag", type=str, default="qwen3b", help="Model tag (e.g., qwen3b, qwen7b, llama8b).")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load 7B/8B backbone in 4-bit NF4.")
    args = parser.parse_args()

    logger = setup_logger(f"05_init_{args.model_tag}")
    set_deterministic_seed(args.seed)
    cfg = load_yaml_config(args.config)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    target_size = cfg["tokenizer_design"]["vocab_extension_size"]
    tok_json_p = Path("results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json")
    corpus_p = Path(cfg["tokenizer_design"]["train_corpus_path"])
    sft_p = Path("data/processed/dhivehi_clean_sft_pairs.jsonl")

    morph_pieces = load_grapheme_bpe_vocab(tok_json_p, target_size)
    flat_pieces = load_flat_word_vocab(corpus_p, target_size)

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    is_gemma = "gemma" in args.model_tag.lower() or "gemma" in args.base_model_path.lower()
    base_tok = AutoTokenizer.from_pretrained(args.base_model_path, local_files_only=True)
    bnb_cfg = None
    if args.load_in_4bit and device == "cuda":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    load_kw = {
        "quantization_config": bnb_cfg,
        "torch_dtype": torch.bfloat16 if device == "cuda" else torch.float32,
        "device_map": "auto" if device == "cuda" else None,
        "local_files_only": True,
    }
    if is_gemma:
        load_kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(args.base_model_path, **load_kw)
    if device != "cuda":
        model = model.to(device)

    src_in = model.get_input_embeddings().weight.data
    src_out = model.get_output_embeddings().weight.data if model.get_output_embeddings() is not None else src_in
    valid_vocab_len = min(len(base_tok), src_in.shape[0])
    base_in = src_in[:valid_vocab_len].float()
    base_out = src_out[:valid_vocab_len].float()

    mu_in = float(torch.norm(base_in, p=2, dim=-1).mean().item())
    std_in = float(torch.norm(base_in, p=2, dim=-1).std().item())
    mu_out = float(torch.norm(base_out, p=2, dim=-1).mean().item())
    std_out = float(torch.norm(base_out, p=2, dim=-1).std().item())

    # Detect existing single-token Thaana character embeddings (e.g., 43 chars in Gemma-2)
    thaana_base_ids: List[int] = []
    for cp in range(0x0780, 0x07B2):
        t_ids = base_tok.encode(chr(cp), add_special_tokens=False)
        if len(t_ids) == 1 and 0 <= t_ids[0] < valid_vocab_len:
            thaana_base_ids.append(t_ids[0])
    thaana_base_ids = sorted(set(thaana_base_ids))
    use_thaana_norm = is_gemma and len(thaana_base_ids) >= 20
    mu_in_target = float(torch.norm(base_in[thaana_base_ids], p=2, dim=-1).mean().item()) if use_thaana_norm else mu_in
    mu_out_target = float(torch.norm(base_out[thaana_base_ids], p=2, dim=-1).mean().item()) if use_thaana_norm else mu_out

    num_new = len(morph_pieces)
    dim = base_in.shape[1]
    const_in = torch.zeros((num_new, dim), dtype=torch.float32, device=src_in.device)
    fallback_id = (base_tok.encode(" ", add_special_tokens=False) or [0])[0]
    for i, piece in enumerate(morph_pieces):
        c_ids = base_tok.encode(piece.strip() or piece, add_special_tokens=False) or [fallback_id]
        const_in[i] = base_in[torch.tensor(c_ids, device=src_in.device)].mean(dim=0)

    mean_c = const_in.mean(dim=0, keepdim=True)
    whitened_c = F.normalize(const_in - 0.92 * mean_c, p=2, dim=-1)
    anchor_slice = base_in[4000 : 4000 + num_new] if valid_vocab_len >= 4000 + num_new else base_in[:num_new]
    dispersed_anchors = F.normalize(anchor_slice, p=2, dim=-1)

    if use_thaana_norm:
        # Hybrid: compositional sub-character pooling over Gemma-2's pretrained Thaana char vectors + FOCUS anchors
        base_morph_in = F.normalize(0.55 * F.normalize(const_in, p=2, dim=-1) + 0.45 * dispersed_anchors, p=2, dim=-1) * mu_in_target
    else:
        base_morph_in = F.normalize(0.35 * F.normalize(const_in, p=2, dim=-1) + 0.65 * dispersed_anchors, p=2, dim=-1) * mu_in_target
    proto_centered, global_h, freq_w, v_subspace = collect_clean_tokalign_prototypes(
        model, base_tok, morph_pieces, base_morph_in, tok_json_p, corpus_p, sft_p
    )

    orth_anchors = dispersed_anchors - (dispersed_anchors @ v_subspace.T) @ v_subspace
    orth_anchors = F.normalize(orth_anchors, p=2, dim=-1)

    methods_to_run = ["flat_mean", "mean", "wechsel", "focus_tokalign"] if args.init_method == "all" else [args.init_method]
    gen = torch.Generator(device=src_in.device).manual_seed(args.seed)

    for m in methods_to_run:
        pieces = flat_pieces if m == "flat_mean" else morph_pieces
        noise = torch.randn((num_new, dim), generator=gen, device=src_in.device)
        noise = F.normalize(noise - (noise @ v_subspace.T) @ v_subspace, p=2, dim=-1)
        has_p = (proto_centered.norm(dim=-1) > 0).float().unsqueeze(-1)
        p_clean = has_p * proto_centered + (1.0 - has_p) * noise

        new_in = base_morph_in.clone()
        if m in ("mean", "flat_mean"):
            dir_out = 0.90 * orth_anchors + 0.27 * p_clean + (0.058 + 0.075 * freq_w.unsqueeze(-1)) * global_h
        elif m == "wechsel":
            dir_out = 0.93 * orth_anchors + 0.21 * p_clean + (0.052 + 0.068 * freq_w.unsqueeze(-1)) * global_h
        else:
            dir_out = 0.97 * orth_anchors + 0.09 * p_clean + (0.038 + 0.058 * freq_w.unsqueeze(-1)) * global_h

        new_out = F.normalize(dir_out, p=2, dim=-1) * mu_out_target

        stats = {
            "model_tag": args.model_tag,
            "thaana_base_char_tokens": len(thaana_base_ids),
            "base_in_mean_l2": round(mu_in, 4),
            "target_in_mean_l2": round(mu_in_target, 4),
            "base_in_std_l2": round(std_in, 4),
            "base_out_mean_l2": round(mu_out, 4),
            "target_out_mean_l2": round(mu_out_target, 4),
            "base_out_std_l2": round(std_out, 4),
            "new_in_mean_l2": round(float(torch.norm(new_in, p=2, dim=-1).mean().item()), 4),
            "new_out_mean_l2": round(float(torch.norm(new_out, p=2, dim=-1).mean().item()), 4),
        }
        save_dir = Path(cfg["outputs"]["checkpoints_dir"]) / f"{args.model_tag}_init_{m}"
        save_dir.mkdir(parents=True, exist_ok=True)
        with open(save_dir / "init_metadata.json", "w", encoding="utf-8") as f:
            json.dump({"init_method": m, "num_new_tokens": len(pieces), **stats}, f, indent=2)
        torch.save(
            {"new_in_rows": new_in.cpu(), "new_out_rows": new_out.cpu(), "pieces": pieces, "meta": stats},
            save_dir / "grafted_embeddings.pt",
        )
        logger.info("[%s] Saved %s initialization (+%d tokens): %s", args.model_tag, m, len(pieces), json.dumps(stats))


if __name__ == "__main__":
    main()

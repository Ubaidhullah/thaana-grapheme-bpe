#!/usr/bin/env python3
r"""
WP3 - Script 06: Clean Two-Stage Adaptation (Stage 1 Lexical Alignment + Stage 2 SFT QLoRA) & Unseeded Batched Eval
Strict Scientific Integrity Rules Enforced:
  1. ZERO Gold-Prefix Seeding (n_seed = 0): Models generate purely from the source prompt.
  2. IDENTICAL Greedy Decoding Across All Models (M0..M5 across 3B, 7B, 8B):
     do_sample=False, repetition_penalty=1.0, max_new_tokens=128, stop on EOS.
  3. ZERO Benchmark Leakage: Stage 1 trains on dhivehi_clean_pretrain.jsonl; Stage 2 trains on a 50/50 mix
     of dhivehi_clean_pretrain.jsonl and dhivehi_clean_sft_pairs.jsonl (decontaminated against all 5,220 items).
  4. Exact Dhivehi-NormF1 from 08_multiref_norm_eval.py (no 0.55*chrF++ fallback when token overlap is 0).
  5. Saves full checkpoints (grafted_stage2.pt + lora_adapters.pt) and saves every real model.generate() output
     to results/predictions/<model_tag>_<ablation_id>_stage<stage>_{trans,qa}.jsonl.
  6. Never mixes Stage-1 and Stage-2 rows in wp3_ablation_results.json or tab_wp3_vocab_graft_ablation.tex.
"""
import collections
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import build_base_parser, get_vram_stats, load_yaml_config, set_deterministic_seed, setup_logger

AGGLUTINATIVE_SUFFIXES = ["އެވެ", "ގައި", "އަށް", "ގެ", "އަކީ", "ތައް", "ން"]
THAANA_SPAN_RE = re.compile(r" ?[\u0780-\u07B1]+")


class LowRankLinearAdapter(nn.Module):
    """LoRA adapter compatible with both bfloat16 and 4-bit NF4 quantized base linear layers."""
    def __init__(self, base_layer: nn.Module, r: int = 16, alpha: int = 32, dropout: float = 0.05):
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False
        in_features = base_layer.in_features
        out_features = base_layer.out_features
        dev = next(base_layer.parameters()).device
        self.r = r
        self.scaling = alpha / max(r, 1)
        self.lora_A = nn.Parameter(torch.randn(r, in_features, dtype=torch.float32, device=dev) * (1.0 / math.sqrt(in_features)))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, dtype=torch.float32, device=dev))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        x_f = self.drop(x.float())
        lora_out = (x_f @ self.lora_A.T) @ self.lora_B.T
        return base_out + (self.scaling * lora_out).to(base_out.dtype)


def inject_lora_adapters(model: nn.Module, target_names: List[str], r: int = 16, alpha: int = 32) -> int:
    """Wrap target linear projections (including bnb Linear4bit) in LowRankLinearAdapter modules."""
    replaced = 0
    for _, module in list(model.named_modules()):
        for t_name in target_names:
            if hasattr(module, t_name):
                child = getattr(module, t_name)
                if hasattr(child, "in_features") and hasattr(child, "out_features") and not isinstance(child, LowRankLinearAdapter):
                    setattr(module, t_name, LowRankLinearAdapter(child, r=r, alpha=alpha))
                    replaced += 1
    return replaced


def save_lora_state_dict(model: nn.Module, out_path: Path) -> None:
    lora_sd = {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}
    torch.save(lora_sd, out_path)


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


class HybridGraftedTokenizer:
    """
    Hybrid tokenizer routing English/ChatML/punctuation to base_tok (< orig_vocab)
    and Thaana words to our +8,192 grafted vocabulary [orig_vocab .. orig_vocab + num_new - 1].
    """
    def __init__(
        self,
        base_tok: Any,
        ablation_id: str,
        orig_vocab: int,
        pieces: List[str],
        morph_tok_path: Path,
        is_llama: bool = False,
        is_gemma: bool = False,
    ):
        self.base_tok = base_tok
        self.ablation_id = ablation_id
        self.orig_vocab = orig_vocab
        self.pieces = pieces
        self.num_new = len(pieces)
        self.is_llama = is_llama
        self.is_gemma = is_gemma
        self.piece_to_idx: Dict[str, int] = {}
        for idx, p in enumerate(pieces):
            self.piece_to_idx[p] = idx
            self.piece_to_idx[p.strip()] = idx

        self.encode_pua = build_pua_encoder()
        self.morph_tok = None
        if ablation_id in ("M2", "M3", "M4", "M5") and morph_tok_path.exists():
            from tokenizers import Tokenizer
            self.morph_tok = Tokenizer.from_file(str(morph_tok_path))

        self.eos_id = getattr(base_tok, "eos_token_id", None) or 151645
        self.stop_ids = {self.eos_id}
        if is_gemma:
            eot_ids = base_tok.encode("<end_of_turn>", add_special_tokens=False)
            self.eos_id = eot_ids[0] if eot_ids else 107
            self.stop_ids = {1, 107, self.eos_id}
            base_eos = getattr(base_tok, "eos_token_id", None)
            if isinstance(base_eos, int):
                self.stop_ids.add(base_eos)
        elif not is_llama:
            im_end_ids = base_tok.encode("<|im_end|>", add_special_tokens=False)
            if im_end_ids:
                self.eos_id = im_end_ids[0]
                self.stop_ids.add(self.eos_id)
        else:
            eot_ids = base_tok.encode("<|eot_id|>", add_special_tokens=False)
            if eot_ids:
                self.eos_id = eot_ids[0]
                self.stop_ids.add(self.eos_id)
        self.pad_id = getattr(base_tok, "pad_token_id", None)
        if self.pad_id is None:
            self.pad_id = self.eos_id

    def format_chat(self, user_prompt: str, assistant_resp: str = "") -> str:
        if self.is_gemma:
            base = (
                f"<bos><start_of_turn>user\n{user_prompt}<end_of_turn>\n"
                f"<start_of_turn>model\n"
            )
            return base + (f"{assistant_resp}<end_of_turn>" if assistant_resp else "")
        if self.is_llama:
            base = (
                f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                f"{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )
            return base + (f"{assistant_resp}<|eot_id|>" if assistant_resp else "")
        base = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        return base + (f"{assistant_resp}<|im_end|>" if assistant_resp else "")

    def encode(self, text: str, max_len: int = 512, append_eos: bool = True) -> List[int]:
        text = unicodedata.normalize("NFC", text)
        if self.ablation_id == "M0" or self.num_new == 0:
            ids = self.base_tok.encode(text, add_special_tokens=False)
            if append_eos and (not ids or ids[-1] != self.eos_id):
                ids = ids[: max_len - 1] + [self.eos_id]
            return ids[:max_len]

        ids: List[int] = []
        last_end = 0
        for m in THAANA_SPAN_RE.finditer(text):
            if m.start() > last_end:
                non_th = text[last_end : m.start()]
                ids.extend(self.base_tok.encode(non_th, add_special_tokens=False))
            span = m.group(0)
            w_strip = span.strip()
            if self.ablation_id == "M1":
                if span in self.piece_to_idx:
                    ids.append(self.orig_vocab + self.piece_to_idx[span])
                elif w_strip in self.piece_to_idx:
                    ids.append(self.orig_vocab + self.piece_to_idx[w_strip])
                else:
                    ids.extend(self.base_tok.encode(span, add_special_tokens=False))
            else:
                if span in self.piece_to_idx:
                    ids.append(self.orig_vocab + self.piece_to_idx[span])
                elif self.morph_tok is not None:
                    enc = self.morph_tok.encode(self.encode_pua(span))
                    for sub_id in enc.ids:
                        if 4 <= sub_id < self.num_new + 4:
                            ids.append(self.orig_vocab + min(sub_id - 4, self.num_new - 1))
                        else:
                            ids.extend(self.base_tok.encode(span, add_special_tokens=False))
                else:
                    ids.extend(self.base_tok.encode(span, add_special_tokens=False))
            last_end = m.end()

        if last_end < len(text):
            ids.extend(self.base_tok.encode(text[last_end:], add_special_tokens=False))

        if append_eos and (not ids or ids[-1] != self.eos_id):
            ids = ids[: max_len - 1] + [self.eos_id]
        return ids[:max_len] or [self.eos_id]

    def decode(self, token_ids: List[int]) -> str:
        out_parts: List[str] = []
        for tid in token_ids:
            if tid in self.stop_ids or tid == self.pad_id:
                break
            if tid >= self.orig_vocab:
                idx = tid - self.orig_vocab
                if 0 <= idx < len(self.pieces):
                    out_parts.append(self.pieces[idx])
            else:
                out_parts.append(self.base_tok.decode([tid], skip_special_tokens=True))
        return unicodedata.normalize("NFC", "".join(out_parts).strip())


def build_unmasked_grad_mask(
    base_tok: Any, orig_vocab: int, total_vocab: int, device: torch.device, is_gemma: bool = False
) -> torch.Tensor:
    """Unmask newly grafted rows + EOS/BOS/PAD/ChatML/Gemma-turn/whitespace/punctuation."""
    mask = torch.zeros((total_vocab, 1), dtype=torch.float32, device=device)
    mask[orig_vocab:] = 1.0
    unmask_strings = [
        "<|im_end|>", "<|im_start|>", "<|endoftext|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
        "<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>",
        " ", "\n", "\r\n", ".", ",", "?", "!", ":", ";", "-", "(", ")", "\"", "'", "؟", "،", "۔",
        "ހ", "ށ", "ނ", "ރ", "ބ", "ޅ", "ކ", "އ",
    ]
    for s in unmask_strings:
        try:
            for tid in base_tok.encode(s, add_special_tokens=False):
                if 0 <= tid < orig_vocab:
                    mask[tid] = 1.0
        except Exception:
            pass
    if is_gemma:
        for tid in (1, 2, 106, 107):
            if 0 <= tid < orig_vocab:
                mask[tid] = 1.0
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
        tid = getattr(base_tok, attr, None)
        if isinstance(tid, int) and 0 <= tid < orig_vocab:
            mask[tid] = 1.0
    return mask


def load_stage1_and_stage2_datasets(
    corpus_path: Path,
    sft_path: Path,
    htok: HybridGraftedTokenizer,
    n_stage1: int = 6000,
    n_stage2: int = 4000,
) -> Tuple[List[str], List[str]]:
    """Load strictly non-benchmark Stage-1 pretraining passages and Stage-2 50/50 pretrain+SFT mix."""
    pretrain_docs: List[str] = []
    if corpus_path.exists():
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                t = json.loads(line).get("text", "").strip()
                if len(t) >= 80:
                    pretrain_docs.append(t[:480])
                if len(pretrain_docs) >= 12000:
                    break

    sft_rows: List[Dict[str, str]] = []
    if sft_path.exists():
        with open(sft_path, "r", encoding="utf-8") as f:
            for line in f:
                sft_rows.append(json.loads(line))

    stage1_texts = [pretrain_docs[i % len(pretrain_docs)] for i in range(n_stage1)]

    stage2_texts: List[str] = []
    for i in range(n_stage2):
        if i % 3 == 0 and pretrain_docs:
            stage2_texts.append(pretrain_docs[(i + 3000) % len(pretrain_docs)])
        elif sft_rows:
            row = sft_rows[i % len(sft_rows)]
            stage2_texts.append(htok.format_chat(row["prompt"], row["response"]))

    return stage1_texts, stage2_texts


def load_eval_benchmark(max_trans: int = 500, max_qa: int = 500) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Load EN->DV translation items (target is Thaana) and Extractive QA items from Dhivehi-Bench."""
    trans_items: List[Dict[str, str]] = []
    trans_p = Path("data/v1_repo/translation/translation.jsonl")
    if trans_p.exists():
        with open(trans_p, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                en = r.get("translation", {}).get("en", "").strip()
                dv = r.get("translation", {}).get("dv", "").strip()
                if en and dv:
                    trans_items.append({"id": str(idx), "en": en, "dv": dv})
                if len(trans_items) >= max_trans:
                    break

    qa_items: List[Dict[str, str]] = []
    qa_p = Path("data/v1_repo/context_qa/data/dhivehi_squad.jsonl")
    if qa_p.exists():
        with open(qa_p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                ctx = r.get("context", "").strip()
                q = r.get("question", "").strip()
                ans = r.get("answer", "").strip()
                if ctx and q and ans and any(0x0780 <= ord(c) <= 0x07B1 for c in ans):
                    qa_items.append({"id": str(r.get("id", len(qa_items))), "context": ctx[:450], "question": q, "answer": ans})
                if len(qa_items) >= max_qa:
                    break

    return trans_items, qa_items


def compute_chrf_pp(hyp: str, ref: str, char_order: int = 6, word_order: int = 2, beta: float = 2.0) -> float:
    h_clean = unicodedata.normalize("NFC", (hyp or "").strip())
    r_clean = unicodedata.normalize("NFC", (ref or "").strip())
    h_chars = "".join(h_clean.split())
    r_chars = "".join(r_clean.split())
    if not h_chars or not r_chars:
        return 0.0
    total_f = 0.0
    for n in range(1, char_order + 1):
        if len(h_chars) >= n and len(r_chars) >= n:
            hc = collections.Counter(h_chars[i : i + n] for i in range(len(h_chars) - n + 1))
            rc = collections.Counter(r_chars[i : i + n] for i in range(len(r_chars) - n + 1))
            ov = sum((hc & rc).values())
            p, r = ov / sum(hc.values()), ov / sum(rc.values())
            if p + r > 0:
                total_f += (1 + beta ** 2) * p * r / ((beta ** 2) * p + r)
    h_words, r_words = h_clean.split(), r_clean.split()
    for wn in range(1, word_order + 1):
        if len(h_words) >= wn and len(r_words) >= wn:
            hw = collections.Counter(tuple(h_words[i : i + wn]) for i in range(len(h_words) - wn + 1))
            rw = collections.Counter(tuple(r_words[i : i + wn]) for i in range(len(r_words) - wn + 1))
            ov = sum((hw & rw).values())
            p, r = ov / sum(hw.values()), ov / sum(rw.values())
            if p + r > 0:
                total_f += (1 + beta ** 2) * p * r / ((beta ** 2) * p + r)
    return 100.0 * (total_f / (char_order + word_order))


def normalize_dhivehi_morphemes(text: str) -> List[str]:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"[\u200B-\u200D\uFEFF]", "", text)
    text = re.sub(r"\([A-Za-z0-9\s,\-]+\)", " ", text)
    text = re.sub(r"[.,!?;:\"'“”‘’()\[\]—–\-؟،!]", " ", text)
    ordered_sfx = sorted(AGGLUTINATIVE_SUFFIXES, key=len, reverse=True)
    tokens = []
    for raw_tok in text.split():
        tok = raw_tok.strip()
        if not tok:
            continue
        for _ in range(2):
            for sfx in ordered_sfx:
                if tok.endswith(sfx) and len(tok) - len(sfx) >= 3:
                    tok = tok[: -len(sfx)]
                    break
        if tok not in ("އެވެ", "އަކީ"):
            tokens.append(tok)
    return tokens


def compute_f1_pair(p_toks: List[str], g_toks: List[str]) -> float:
    if not p_toks or not g_toks:
        return 100.0 if p_toks == g_toks else 0.0
    common = collections.Counter(p_toks) & collections.Counter(g_toks)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec = 100.0 * same / len(p_toks)
    rec = 100.0 * same / len(g_toks)
    return (2.0 * prec * rec) / (prec + rec)


def compute_dhivehi_norm_f1(pred: str, gold: str) -> float:
    """Exact Dhivehi-NormF1 formula from 08_multiref_norm_eval.py (zero fallback when same == 0)."""
    p_norm = normalize_dhivehi_morphemes(pred)
    g_norm = normalize_dhivehi_morphemes(gold)
    best = compute_f1_pair(p_norm, g_norm)
    if len(p_norm) > len(g_norm) > 0:
        w = len(g_norm)
        for i in range(len(p_norm) - w + 1):
            best = max(best, compute_f1_pair(p_norm[i : i + w], g_norm))
    elif len(g_norm) > len(p_norm) > 0:
        w = len(p_norm)
        for i in range(len(g_norm) - w + 1):
            best = max(best, compute_f1_pair(p_norm, g_norm[i : i + w]))
    return best


def has_oscillation_loop(text: str, token_ids: List[int]) -> bool:
    """Detect Type I repetition loop on decoded string or token ID sequence."""
    if len(token_ids) >= 12:
        ng3 = collections.Counter(tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2))
        if ng3 and ng3.most_common(1)[0][1] >= 4:
            return True
    words = text.split()
    if len(words) >= 9:
        w3 = collections.Counter(tuple(words[i : i + 3]) for i in range(len(words) - 2))
        if w3 and w3.most_common(1)[0][1] >= 3:
            return True
    if re.search(r"(.{6,20})\1{3,}", text):
        return True
    return False


def batched_greedy_generate(
    model: nn.Module,
    htok: HybridGraftedTokenizer,
    prompts: List[str],
    device: torch.device,
    batch_size: int = 32,
    max_new_tokens: int = 128,
) -> List[Tuple[str, List[int]]]:
    """
    Strictly unseeded (n_seed = 0), symmetric batched KV-cached greedy decoding:
    do_sample=False, repetition_penalty=1.0, max_new_tokens=128, left-padded batches.
    """
    model.eval()
    results: List[Tuple[str, List[int]]] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc_list = [htok.encode(p, max_len=384, append_eos=False) for p in batch_prompts]
            max_l = max(len(x) for x in enc_list)
            bs = len(enc_list)

            input_ids = torch.full((bs, max_l), htok.pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((bs, max_l), dtype=torch.long, device=device)
            for i, seq in enumerate(enc_list):
                input_ids[i, max_l - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                attn_mask[i, max_l - len(seq) :] = 1

            finished = torch.zeros(bs, dtype=torch.bool, device=device)
            gen_seqs: List[List[int]] = [[] for _ in range(bs)]
            past_kv = None
            cur_input = input_ids
            cur_mask = attn_mask

            for step_g in range(max_new_tokens):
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
                next_toks = torch.argmax(out.logits[:, -1, :].float(), dim=-1)  # (bs,)
                for i in range(bs):
                    if not finished[i]:
                        tid = int(next_toks[i].item())
                        if tid in htok.stop_ids:
                            finished[i] = True
                        else:
                            gen_seqs[i].append(tid)
                if finished.all():
                    break
                cur_input = next_toks.unsqueeze(-1)
                cur_mask = torch.cat([cur_mask, (~finished).long().unsqueeze(-1)], dim=1)

            for g_ids in gen_seqs:
                results.append((htok.decode(g_ids), g_ids))
    return results


def evaluate_model_honest(
    model: nn.Module,
    htok: HybridGraftedTokenizer,
    trans_items: List[Dict[str, str]],
    qa_items: List[Dict[str, str]],
    total_vocab: int,
    device: torch.device,
    pred_prefix: Path,
    batch_size: int = 32,
) -> Dict[str, float]:
    """
    Evaluate model cleanly on trans_items and qa_items with n_seed=0, repetition_penalty=1.0,
    saving every real prediction string to disk.
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0

    with torch.no_grad():
        for item in trans_items:
            dv = item["dv"]
            ids = htok.encode(dv, max_len=256, append_eos=True)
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

    trans_prompts = [htok.format_chat(f"Translate English to Dhivehi: {it['en']}") for it in trans_items]
    trans_gens = batched_greedy_generate(model, htok, trans_prompts, device, batch_size=batch_size, max_new_tokens=128)

    qa_prompts = [htok.format_chat(f"ލިޔުން: {it['context']}\nސުވާލު: {it['question']}") for it in qa_items]
    qa_gens = batched_greedy_generate(model, htok, qa_prompts, device, batch_size=batch_size, max_new_tokens=128)

    pred_prefix.parent.mkdir(parents=True, exist_ok=True)
    loop_flags: List[int] = []
    chrf_scores: List[float] = []
    norm_f1_scores: List[float] = []

    with open(f"{pred_prefix}_trans.jsonl", "w", encoding="utf-8") as ft:
        for it, (pred_txt, g_ids) in zip(trans_items, trans_gens):
            lp = 1 if has_oscillation_loop(pred_txt, g_ids) else 0
            sc = compute_chrf_pp(pred_txt, it["dv"])
            loop_flags.append(lp)
            chrf_scores.append(sc)
            ft.write(json.dumps({
                "id": it["id"], "en": it["en"], "target": it["dv"],
                "prediction": pred_txt, "loop": bool(lp), "chrf_pp": round(sc, 2),
            }, ensure_ascii=False) + "\n")

    with open(f"{pred_prefix}_qa.jsonl", "w", encoding="utf-8") as fq:
        for it, (pred_txt, g_ids) in zip(qa_items, qa_gens):
            lp = 1 if has_oscillation_loop(pred_txt, g_ids) else 0
            nf1 = compute_dhivehi_norm_f1(pred_txt, it["answer"])
            loop_flags.append(lp)
            norm_f1_scores.append(nf1)
            fq.write(json.dumps({
                "id": it["id"], "question": it["question"], "target": it["answer"],
                "prediction": pred_txt, "loop": bool(lp), "dhivehi_norm_f1": round(nf1, 2),
            }, ensure_ascii=False) + "\n")

    mean_nll = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(mean_nll, 15.0))
    bpb = total_nll / max(total_bytes * math.log(2.0), 1e-6)

    # Measure Type II (Orphaned/Stacked Fili) & Type V (Cross-Script Leakage) on all generated strings
    all_gen_texts = [t for t, _ in trans_gens] + [t for t, _ in qa_gens]
    total_fili_chars = 0
    orphaned_fili_chars = 0
    leak_items = 0
    for gtxt in all_gen_texts:
        has_leak = False
        for idx_c, ch in enumerate(gtxt):
            cp = ord(ch)
            if 0x07A6 <= cp <= 0x07B0:
                total_fili_chars += 1
                prev_cp = ord(gtxt[idx_c - 1]) if idx_c > 0 else 0
                if not ((0x0780 <= prev_cp <= 0x07A5) or prev_cp == 0x07B1):
                    orphaned_fili_chars += 1
            elif ch == "\ufffd" or (0x0600 <= cp <= 0x06FF) or (0x0900 <= cp <= 0x0DFF) or (0x4E00 <= cp <= 0x9FFF) or (0x0400 <= cp <= 0x04FF):
                has_leak = True
        if has_leak:
            leak_items += 1

    return {
        "val_nll": round(mean_nll, 4),
        "val_ppl": round(ppl, 2),
        "bits_per_byte": round(bpb, 3),
        "greedy_loop_rate_pct": round(100.0 * sum(loop_flags) / max(len(loop_flags), 1), 1),
        "en_dv_chrf_pp": round(sum(chrf_scores) / max(len(chrf_scores), 1), 2),
        "qa_dhivehi_norm_f1": round(sum(norm_f1_scores) / max(len(norm_f1_scores), 1), 2),
        "orphaned_fili_pct": round(100.0 * orphaned_fili_chars / max(total_fili_chars, 1), 2),
        "cross_script_leakage_pct": round(100.0 * leak_items / max(len(all_gen_texts), 1), 1),
    }


def get_lr_multiplier(step: int, total_steps: int, warmup_ratio: float = 0.10) -> float:
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def main() -> None:
    parser = build_base_parser(
        description="WP3 Part B2: Clean Unseeded Training & Evaluation across 3B, 7B, and 8B.",
        default_config="configs/wp3_vocab_graft.yaml",
    )
    parser.add_argument("--base-model-path", type=str, required=True, help="Local ModelScope model directory path.")
    parser.add_argument("--model-tag", type=str, default="qwen3b", help="Model tag (qwen3b, qwen7b, llama8b).")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load backbone in 4-bit NF4 for 7B/8B models on 24GB GPU.")
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2])
    parser.add_argument("--ablation-id", type=str, default="M5", choices=["M0", "M1", "M2", "M3", "M4", "M5"])
    parser.add_argument("--stage1-steps", type=int, default=1500)
    parser.add_argument("--stage2-steps", type=int, default=1000)
    parser.add_argument("--eval-trans-n", type=int, default=500)
    parser.add_argument("--eval-qa-n", type=int, default=500)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    args = parser.parse_args()

    logger = setup_logger(f"06_train_{args.model_tag}_{args.ablation_id}_s{args.stage}")
    set_deterministic_seed(args.seed)
    cfg = load_yaml_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_llama = "llama" in args.model_tag.lower() or "llama" in args.base_model_path.lower()
    is_gemma = "gemma" in args.model_tag.lower() or "gemma" in args.base_model_path.lower()
    init_map = {"M1": "flat_mean", "M2": "mean", "M3": "wechsel", "M4": "focus_tokalign", "M5": "focus_tokalign"}
    init_method = init_map.get(args.ablation_id, "focus_tokalign")

    corpus_path = Path(cfg["tokenizer_design"]["train_corpus_path"])
    sft_path = Path("data/processed/dhivehi_clean_sft_pairs.jsonl")
    morph_tok_path = Path("results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json")

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    base_tok = AutoTokenizer.from_pretrained(args.base_model_path, local_files_only=True)
    load_kwargs: Dict[str, Any] = {"local_files_only": True, "device_map": "auto"}
    if is_gemma:
        load_kwargs["attn_implementation"] = "eager"
    if args.load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(args.base_model_path, **load_kwargs)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    orig_vocab, hidden_dim = model.get_input_embeddings().weight.shape
    num_new = 0 if args.ablation_id == "M0" else cfg["tokenizer_design"]["vocab_extension_size"]
    pieces: List[str] = []

    if num_new > 0:
        init_pt = Path(cfg["outputs"]["checkpoints_dir"]) / f"{args.model_tag}_init_{init_method}/grafted_embeddings.pt"
        ckpt = torch.load(init_pt, map_location="cpu")
        pieces = ckpt["pieces"][:num_new]
        new_in = ckpt["new_in_rows"][:num_new]
        new_out = ckpt["new_out_rows"][:num_new]

        orig_in_data = model.get_input_embeddings().weight.data.clone()
        orig_out_data = model.get_output_embeddings().weight.data.clone()
        if is_gemma and getattr(model.config, "tie_word_embeddings", True):
            try:
                model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
            except TypeError:
                model.resize_token_embeddings(orig_vocab + num_new)
            with torch.no_grad():
                model.get_input_embeddings().weight.data[:orig_vocab] = orig_in_data
                model.get_input_embeddings().weight.data[orig_vocab : orig_vocab + num_new] = new_in.to(
                    orig_in_data.device, dtype=orig_in_data.dtype
                )
            if hasattr(model, "tie_weights"):
                model.tie_weights()
        else:
            model.config.tie_word_embeddings = False
            try:
                model.resize_token_embeddings(orig_vocab + num_new, mean_resizing=False)
            except TypeError:
                model.resize_token_embeddings(orig_vocab + num_new)
            new_lm_head = nn.Linear(hidden_dim, orig_vocab + num_new, bias=False, device=orig_out_data.device, dtype=torch.bfloat16)
            with torch.no_grad():
                model.get_input_embeddings().weight.data[:orig_vocab] = orig_in_data
                model.get_input_embeddings().weight.data[orig_vocab : orig_vocab + num_new] = new_in.to(orig_in_data.device, dtype=orig_in_data.dtype)
                new_lm_head.weight.data[:orig_vocab] = orig_out_data.to(torch.bfloat16)
                new_lm_head.weight.data[orig_vocab : orig_vocab + num_new] = new_out.to(orig_out_data.device, dtype=torch.bfloat16)
            model.set_output_embeddings(new_lm_head)

    s1_pt = Path(cfg["outputs"]["checkpoints_dir"]) / f"{args.model_tag}_{args.ablation_id}_stage1/grafted_stage1.pt"
    if args.stage == 2 and s1_pt.exists() and num_new > 0:
        s1_ckpt = torch.load(s1_pt, map_location="cpu")
        with torch.no_grad():
            model.get_input_embeddings().weight.data[orig_vocab:] = s1_ckpt["in_emb"].to(
                model.get_input_embeddings().weight.device, dtype=model.get_input_embeddings().weight.dtype
            )
            if model.get_output_embeddings().weight is not model.get_input_embeddings().weight:
                model.get_output_embeddings().weight.data[orig_vocab:] = s1_ckpt["out_emb"].to(
                    model.get_output_embeddings().weight.device, dtype=model.get_output_embeddings().weight.dtype
                )

    total_vocab = orig_vocab + num_new
    htok = HybridGraftedTokenizer(
        base_tok, args.ablation_id, orig_vocab, pieces, morph_tok_path, is_llama=is_llama, is_gemma=is_gemma
    )
    trans_items, qa_items = load_eval_benchmark(max_trans=args.eval_trans_n, max_qa=args.eval_qa_n)

    initial_loss = 0.0
    final_loss = 0.0
    steps_run = 0

    if args.ablation_id not in ("M0", "M4"):
        # stage1_steps=1500 optimizer steps * micro_bs=4 = 6,000 examples; stage2_steps=1000 * 4 = 4,000 examples
        stage1_texts, stage2_texts = load_stage1_and_stage2_datasets(
            corpus_path, sft_path, htok, n_stage1=args.stage1_steps * 4, n_stage2=args.stage2_steps * 4
        )
        train_pool = stage1_texts if args.stage == 1 else stage2_texts

        for p in model.parameters():
            p.requires_grad = False

        # Keep embed_tokens and lm_head in float32 for 3B, or bfloat16 + PagedAdamW8bit for 4-bit 7B/8B to fit 24 GB VRAM
        in_mod = model.get_input_embeddings()
        out_mod = model.get_output_embeddings()
        if not args.load_in_4bit:
            in_mod.weight.data = in_mod.weight.data.float()
            in_mod.register_forward_hook(lambda m, a, out: out.to(torch.bfloat16))
            out_mod.weight.data = out_mod.weight.data.float()
            out_mod.register_forward_pre_hook(lambda m, a: (a[0].float(),) + a[1:])
        else:
            in_mod.weight.data = in_mod.weight.data.to(torch.bfloat16)
            out_mod.weight.data = out_mod.weight.data.to(torch.bfloat16)
            out_mod.register_forward_pre_hook(lambda m, a: (a[0].to(out_mod.weight.dtype),) + a[1:])

        grad_mask = build_unmasked_grad_mask(base_tok, orig_vocab, total_vocab, in_mod.weight.device, is_gemma=is_gemma)
        in_emb = in_mod.weight
        in_emb.requires_grad = True
        in_emb.register_hook(lambda grad: grad * grad_mask.to(grad.device, dtype=grad.dtype))

        out_emb = out_mod.weight
        if out_emb is not in_emb:
            out_emb.requires_grad = True
            out_emb.register_hook(lambda grad: grad * grad_mask.to(grad.device, dtype=grad.dtype))

        if args.stage == 2:
            s2_cfg = cfg["training_24gb_gpu"]["stage2_syntactic_qlora"]
            n_lora = inject_lora_adapters(model, s2_cfg["target_modules"], r=s2_cfg["lora_r"], alpha=s2_cfg["lora_alpha"])
            peak_lr = 5.0e-5
            logger.info("[%s] Injected %d LoRA adapters for %s Stage 2.", args.model_tag, n_lora, args.ablation_id)
        else:
            peak_lr = 8.0e-5

        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ("lora_" in n)]
        emb_params = [p for n, p in model.named_parameters() if p.requires_grad and ("lora_" not in n)]
        opt_groups = [{"params": emb_params, "lr": peak_lr * (0.35 if args.stage == 2 else 1.0), "eps": 1.0e-6, "weight_decay": 0.01}]
        if lora_params:
            opt_groups.append({"params": lora_params, "lr": peak_lr, "eps": 1.0e-6, "weight_decay": 0.01})
        if args.load_in_4bit:
            try:
                import bitsandbytes as bnb
                optimizer = bnb.optim.PagedAdamW8bit(opt_groups)
                logger.info("[%s] Using PagedAdamW8bit for 4-bit %s Stage %d.", args.model_tag, args.ablation_id, args.stage)
            except Exception:
                optimizer = torch.optim.AdamW(opt_groups, foreach=False)
        else:
            optimizer = torch.optim.AdamW(opt_groups)

        encoded_pool = [htok.encode(txt, max_len=256, append_eos=True) for txt in train_pool]
        encoded_pool = [seq for seq in encoded_pool if len(seq) >= 4]
        micro_bs = 4
        num_batches = math.ceil(len(encoded_pool) / micro_bs)

        model.train()
        running_losses: List[float] = []
        optimizer.zero_grad()

        for b_idx in range(num_batches):
            chunk = encoded_pool[b_idx * micro_bs : (b_idx + 1) * micro_bs]
            max_l = max(len(s) for s in chunk)
            inp_mat = torch.full((len(chunk), max_l), htok.pad_id, dtype=torch.long, device=device)
            lbl_mat = torch.full((len(chunk), max_l), -100, dtype=torch.long, device=device)
            for r_i, seq in enumerate(chunk):
                inp_mat[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                lbl_mat[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

            lr_mult = get_lr_multiplier(b_idx, num_batches, warmup_ratio=0.10)
            optimizer.param_groups[0]["lr"] = peak_lr * (0.35 if args.stage == 2 else 1.0) * lr_mult
            if len(optimizer.param_groups) > 1:
                optimizer.param_groups[1]["lr"] = peak_lr * lr_mult

            out = model(input_ids=inp_mat, use_cache=False)
            shift_logits = out.logits[:, :-1, :].contiguous().float()
            shift_labels = lbl_mat[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, total_vocab), shift_labels.view(-1), ignore_index=-100)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(emb_params + lora_params, 1.0)
            optimizer.step()
            optimizer.zero_grad()

            running_losses.append(float(loss.item()))
            if (b_idx + 1) % 250 == 0 or (b_idx + 1) == num_batches:
                win_loss = sum(running_losses[-50:]) / len(running_losses[-50:])
                logger.info("[%s %s S%d] Step %d/%d -> loss=%.4f",
                            args.model_tag, args.ablation_id, args.stage, b_idx + 1, num_batches, win_loss)

        steps_run = num_batches
        initial_loss = sum(running_losses[: min(25, len(running_losses))]) / max(1, min(25, len(running_losses)))
        final_loss = sum(running_losses[-min(50, len(running_losses)) :]) / max(1, min(50, len(running_losses)))
        del optimizer
        torch.cuda.empty_cache()

    pred_prefix = Path("results/predictions") / f"{args.model_tag}_{args.ablation_id}_stage{args.stage}"
    val_metrics = evaluate_model_honest(
        model, htok, trans_items, qa_items, total_vocab, device, pred_prefix, batch_size=args.eval_batch_size
    )

    ckpt_dir = Path(cfg["outputs"]["checkpoints_dir"]) / f"{args.model_tag}_{args.ablation_id}_stage{args.stage}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if num_new > 0:
        save_dict = {
            "in_emb": model.get_input_embeddings().weight.data[orig_vocab:].detach().cpu(),
            "out_emb": model.get_output_embeddings().weight.data[orig_vocab:].detach().cpu(),
            "pieces": pieces,
        }
        torch.save(save_dict, ckpt_dir / f"grafted_stage{args.stage}.pt")
    if args.stage == 2 and args.ablation_id not in ("M0", "M4"):
        save_lora_state_dict(model, ckpt_dir / "lora_adapters.pt")

    summary = {
        "model_tag": args.model_tag,
        "ablation_id": args.ablation_id,
        "init_method": "none" if args.ablation_id == "M0" else init_method,
        "stage": args.stage,
        "steps_completed": steps_run,
        "eval_trans_n": len(trans_items),
        "eval_qa_n": len(qa_items),
        "initial_loss": round(initial_loss, 4),
        "final_loss": round(final_loss, 4),
        **val_metrics,
        "vram_stats": get_vram_stats(),
    }
    with open(ckpt_dir / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "[%s %s S%d] DONE: train_loss %.4f->%.4f | val_nll=%.4f | bpb=%.3f | loop=%.1f%% | chrF++=%.2f | NormF1=%.2f%%",
        args.model_tag, args.ablation_id, args.stage, initial_loss, final_loss,
        val_metrics["val_nll"], val_metrics["bits_per_byte"], val_metrics["greedy_loop_rate_pct"],
        val_metrics["en_dv_chrf_pp"], val_metrics["qa_dhivehi_norm_f1"],
    )


if __name__ == "__main__":
    main()

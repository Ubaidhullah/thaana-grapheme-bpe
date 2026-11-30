#!/usr/bin/env python3
"""
Apples-to-apples intrinsic tokenizer comparison against AraToken-style
SentencePiece Unigram on Dhivehi/Thaana (strictly local CPU, read-only on
results/tokenizers/thaana_grapheme_bpe_8192/ and results/wp3_ablation_results.json).
"""
import collections
import glob
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Set, Tuple

import sentencepiece as spm
from tokenizers import Tokenizer

FILI_SET = {chr(cp) for cp in range(0x07A6, 0x07B1)}
BYTE_TOK_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def build_pua_codec():
    akuru_list = list(range(0x0780, 0x07A6)) + [0x07B1]
    fili_list = list(range(0x07A6, 0x07B1))
    pair_to_pua, pua_to_pair = {}, {}
    pua_cp = 0xE000
    for a in akuru_list:
        for fl in fili_list:
            pair_to_pua[chr(a) + chr(fl)] = chr(pua_cp)
            pua_to_pair[chr(pua_cp)] = chr(a) + chr(fl)
            pua_cp += 1
    pair_pat = re.compile("|".join(re.escape(k) for k in sorted(pair_to_pua.keys(), key=len, reverse=True)))
    pua_pat = re.compile("|".join(re.escape(k) for k in pua_to_pair.keys()))
    return (
        lambda s: pair_pat.sub(lambda m: pair_to_pua[m.group(0)], s),
        lambda s: pua_pat.sub(lambda m: pua_to_pair[m.group(0)], s),
    )


def load_heldout_dhivehi_bench() -> List[str]:
    texts: List[str] = []
    trans_p = Path("data/v1_repo/translation/translation.jsonl")
    if trans_p.exists():
        with open(trans_p, "r", encoding="utf-8") as f:
            for line in f:
                dv = json.loads(line).get("translation", {}).get("dv", "").strip()
                if dv:
                    texts.append(unicodedata.normalize("NFC", dv))

    qa_p = Path("data/v1_repo/context_qa/data/dhivehi_squad.jsonl")
    if qa_p.exists():
        with open(qa_p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                for k in ("context", "question"):
                    v = str(r.get(k) or "").strip()
                    if v:
                        texts.append(unicodedata.normalize("NFC", v))
                ans = r.get("answer", "")
                if isinstance(ans, dict):
                    ans = (ans.get("text") or [""])[0]
                if str(ans).strip():
                    texts.append(unicodedata.normalize("NFC", str(ans).strip()))

    mcq_p = Path("data/v1_repo/mcq/data/mcq_dataset_v2.jsonl")
    if mcq_p.exists():
        with open(mcq_p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                q = str(r.get("question") or "").strip()
                opts = [str(o).strip() for o in (r.get("options") or r.get("choices") or []) if str(o).strip()]
                comb = " ".join([q] + opts).strip()
                if comb:
                    texts.append(unicodedata.normalize("NFC", comb))
    return texts


def eval_tokenizer_pieces(texts: List[str], encode_pieces_fn) -> Dict[str, float]:
    total_words = 0
    total_chars = 0
    total_tokens = 0
    orphaned_fili_tokens = 0
    total_fili_chars = 0
    detached_fili_chars = 0
    byte_fallback_tokens = 0

    for txt in texts:
        words = txt.split()
        total_words += len(words)
        total_chars += len(txt)
        for ch in txt:
            if ch in FILI_SET:
                total_fili_chars += 1

        pieces = encode_pieces_fn(txt)
        total_tokens += len(pieces)
        for p in pieces:
            if BYTE_TOK_RE.match(p):
                byte_fallback_tokens += 1
                continue
            p_clean = p.lstrip("▁ ")
            if p_clean and p_clean[0] in FILI_SET:
                orphaned_fili_tokens += 1
                detached_fili_chars += 1

    return {
        "total_tokens": total_tokens,
        "fertility_tok_per_word": round(total_tokens / max(total_words, 1), 3),
        "compression_char_per_tok": round(total_chars / max(total_tokens, 1), 3),
        "orphaned_fili_tok_pct": round(100.0 * orphaned_fili_tokens / max(total_tokens, 1), 3),
        "detached_fili_char_pct": round(100.0 * detached_fili_chars / max(total_fili_chars, 1), 3),
        "byte_fallback_pct": round(100.0 * byte_fallback_tokens / max(total_tokens, 1), 3),
    }


def main() -> None:
    encode_pua, decode_pua = build_pua_codec()
    corpus_p = Path("data/processed/dhivehi_clean_pretrain.jsonl")

    sp_raw_dir = Path("results/tokenizers/sp_unigram_raw_8192")
    sp_morph_dir = Path("results/tokenizers/sp_unigram_grapheme_8192")
    sp_raw_dir.mkdir(parents=True, exist_ok=True)
    sp_morph_dir.mkdir(parents=True, exist_ok=True)

    raw_txt_p = sp_raw_dir / "train_raw.txt"
    pua_txt_p = sp_morph_dir / "train_pua.txt"

    word_counts: collections.Counter = collections.Counter()
    doc_count = 0
    with open(corpus_p, "r", encoding="utf-8") as fin, \
         open(raw_txt_p, "w", encoding="utf-8") as fraw, \
         open(pua_txt_p, "w", encoding="utf-8") as fpua:
        for line in fin:
            txt = unicodedata.normalize("NFC", json.loads(line).get("text", "").strip())
            if not txt:
                continue
            doc_count += 1
            fraw.write(txt + "\n")
            fpua.write(encode_pua(txt) + "\n")
            for w in txt.split():
                w_c = w.strip(".,!?;:\"'()[]؟،")
                if len(w_c) >= 3 and any(0x0780 <= ord(c) <= 0x07B1 for c in w_c):
                    word_counts[w_c] += 1

    print(f"Loaded {doc_count} documents from {corpus_p}.")

    # Train SP-Unigram (Raw)
    if not (sp_raw_dir / "sp.model").exists():
        spm.SentencePieceTrainer.train(
            input=str(raw_txt_p),
            model_prefix=str(sp_raw_dir / "sp"),
            vocab_size=8192,
            model_type="unigram",
            character_coverage=1.0,
            byte_fallback=True,
            input_sentence_size=doc_count,
            shuffle_input_sentence=True,
            num_threads=8,
        )
    sp_raw = spm.SentencePieceProcessor(model_file=str(sp_raw_dir / "sp.model"))

    # Train Thaana-GraphemeUnigram (PUA-Constrained)
    if not (sp_morph_dir / "sp.model").exists():
        spm.SentencePieceTrainer.train(
            input=str(pua_txt_p),
            model_prefix=str(sp_morph_dir / "sp"),
            vocab_size=8192,
            model_type="unigram",
            character_coverage=1.0,
            byte_fallback=True,
            input_sentence_size=doc_count,
            shuffle_input_sentence=True,
            num_threads=8,
        )
    sp_morph = spm.SentencePieceProcessor(model_file=str(sp_morph_dir / "sp.model"))

    # Load existing frozen Thaana-GraphemeBPE (+8,192) read-only
    bpe_tok = Tokenizer.from_file("results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json")

    # Flat Word +8,192 (OOV -> UTF-8 bytes)
    flat_vocab = {w for w, _ in word_counts.most_common(8192)}

    bench_texts = load_heldout_dhivehi_bench()
    print(f"Evaluating on {len(bench_texts)} held-out Dhivehi-Bench segments...")

    def enc_sp_raw(t: str) -> List[str]:
        return sp_raw.encode(t, out_type=str)

    def enc_sp_morph(t: str) -> List[str]:
        return [decode_pua(p) for p in sp_morph.encode(encode_pua(t), out_type=str)]

    def enc_bpe_morph(t: str) -> List[str]:
        return [decode_pua(p) for p in bpe_tok.encode(encode_pua(t)).tokens]

    def enc_flat_word(t: str) -> List[str]:
        out: List[str] = []
        for w in t.split():
            w_c = w.strip(".,!?;:\"'()[]؟،")
            if w_c in flat_vocab:
                out.append("▁" + w_c)
            else:
                for b in w.encode("utf-8"):
                    out.append(f"<0x{b:02X}>")
        return out

    results = {
        "corpus_docs": doc_count,
        "heldout_segments": len(bench_texts),
        "tokenizers": {
            "SP-Unigram (Raw, +8k)": eval_tokenizer_pieces(bench_texts, enc_sp_raw),
            "Thaana-GraphemeUnigram (PUA, +8k)": eval_tokenizer_pieces(bench_texts, enc_sp_morph),
            "Thaana-GraphemeBPE (PUA, +8k)": eval_tokenizer_pieces(bench_texts, enc_bpe_morph),
            "Flat Word (+8k, OOV->Bytes)": eval_tokenizer_pieces(bench_texts, enc_flat_word),
        },
    }

    # Vocabulary overlap between Thaana-GraphemeUnigram and Thaana-GraphemeBPE
    unigram_vocab_norm = {
        decode_pua(sp_morph.id_to_piece(i)).replace("▁", "").strip()
        for i in range(sp_morph.get_piece_size())
        if not BYTE_TOK_RE.match(sp_morph.id_to_piece(i))
    } - {"<unk>", "<s>", "</s>", ""}
    bpe_vocab_norm = {
        decode_pua(tok).replace("▁", "").replace("Ġ", "").strip()
        for tok in bpe_tok.get_vocab().keys()
    } - {"<unk>", "<s>", "</s>", "<pad>", ""}
    overlap = len(unigram_vocab_norm & bpe_vocab_norm)
    results["vocab_overlap_unigram_vs_bpe"] = {
        "unigram_clean_types": len(unigram_vocab_norm),
        "bpe_clean_types": len(bpe_vocab_norm),
        "shared_types": overlap,
        "overlap_pct_of_8192": round(100.0 * overlap / 8192.0, 2),
    }

    out_p = Path("results/wp3_sentencepiece_comparison.json")
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Clean up large temp train text files to keep repo tidy
    raw_txt_p.unlink(missing_ok=True)
    pua_txt_p.unlink(missing_ok=True)

    print("\n=== Intrinsic Tokenizer Comparison on Held-Out Dhivehi-Bench ===")
    print(f"{'Tokenizer':<32} | {'Fertility':>9} | {'Comp (c/t)':>10} | {'OrphFiliTok%':>12} | {'DetFiliChar%':>12} | {'ByteFB%':>8}")
    print("-" * 96)
    for name, m in results["tokenizers"].items():
        print(
            f"{name:<32} | {m['fertility_tok_per_word']:>8.3f}x | {m['compression_char_per_tok']:>10.3f} | "
            f"{m['orphaned_fili_tok_pct']:>11.3f}% | {m['detached_fili_char_pct']:>11.3f}% | {m['byte_fallback_pct']:>7.3f}%"
        )
    ov = results["vocab_overlap_unigram_vs_bpe"]
    print(f"\nVocab Overlap (Thaana-GraphemeUnigram vs. Thaana-GraphemeBPE): {ov['shared_types']}/8192 ({ov['overlap_pct_of_8192']}%)")
    print(f"Saved results to {out_p}")


if __name__ == "__main__":
    main()

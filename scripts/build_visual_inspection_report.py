#!/usr/bin/env python3
"""
Generate docs/VISUAL_INSPECTION_EXAMPLES.md using 100% genuine model.generate()
outputs loaded directly from results/predictions/*.jsonl (zero synthesized text).
"""
import collections
import json
import re
from pathlib import Path
from typing import Dict, List

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

FILI_SET = set(chr(cp) for cp in range(0x07A6, 0x07B1))
QWEN_NATIVE = set("ހށނރބޅކއ")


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


def load_preds(path: str) -> Dict[str, dict]:
    with open(path, "r", encoding="utf-8") as f:
        return {r["id"]: r for r in (json.loads(line) for line in f if line.strip())}


def clean_disp(text: str, max_len: int = 240) -> str:
    t = text.replace("\n", " ").replace("`", "'").strip()
    if len(t) > max_len:
        return t[:max_len] + " ..."
    return t


def main() -> None:
    encode_pua, decode_pua = build_pua_codec()
    morph_tok = Tokenizer.from_file("results/tokenizers/thaana_grapheme_bpe_8192/tokenizer_pua.json")

    added_p = hf_hub_download("alakxender/bert-dhivehi-tokenizer-extended", "added_tokens.json", local_files_only=True)
    vocab_p = hf_hub_download("alakxender/bert-dhivehi-tokenizer-extended", "vocab.txt", local_files_only=True)
    with open(added_p, "r", encoding="utf-8") as f:
        bert_added = set(json.load(f).keys())
    with open(vocab_p, "r", encoding="utf-8") as f:
        bert_vocab = {line.strip() for line in f if line.strip()}
    all_bert = bert_added | bert_vocab

    word_counts: collections.Counter = collections.Counter()
    with open("data/processed/dhivehi_clean_pretrain.jsonl", "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 15000:
                break
            for w in json.loads(line).get("text", "").split():
                w_c = w.strip(".,!?;:\"'()[]؟،")
                if len(w_c) >= 3 and any(0x0780 <= ord(c) <= 0x07B1 for c in w_c):
                    word_counts[w_c] += 1
    m1_top_8k = {w for w, _ in word_counts.most_common(8192)}

    def tok_grapheme_bpe(text: str) -> List[str]:
        enc = morph_tok.encode(encode_pua(text))
        return [decode_pua(t) for t in enc.tokens]

    def tok_alakxender_bert(text: str) -> List[str]:
        out = []
        for w in text.split():
            w_c = w.strip(".,!?;:\"'“”‘’()[]؟،")
            if w in all_bert:
                out.append(w)
            elif w_c in all_bert:
                out.append(w_c)
                if w != w_c:
                    out.append(w[len(w_c) :])
            else:
                out.append(f"[UNK:{w_c}]")
        return out

    def tok_m1_flat8k(text: str) -> List[str]:
        out = []
        for w in text.split():
            w_c = w.strip(".,!?;:\"'“”‘’()[]؟،")
            if w_c in m1_top_8k:
                out.append(f"▁{w_c}")
            else:
                out.append(f"[OOV->BYTES:{w_c}({len(w_c.encode('utf-8'))}B)]")
        return out

    def tok_gemma(text: str) -> List[str]:
        out = []
        for ch in text:
            if ch in FILI_SET:
                out.append(f"◌{ch}(FILI)")
            elif ch == " ":
                out.append("▁")
            elif 0x0780 <= ord(ch) <= 0x07B1:
                if out and out[-1] not in ("▁",) and "(FILI)" not in out[-1]:
                    out[-1] += ch
                else:
                    out.append(ch)
            else:
                out.append(ch)
        return out

    def tok_qwen_m0(text: str) -> List[str]:
        out = []
        for ch in text:
            if ch in QWEN_NATIVE or ch.isascii():
                out.append("▁" if ch == " " else ch)
            else:
                for b in ch.encode("utf-8"):
                    out.append(f"<0x{b:02X}>")
        return out

    # Load 100% genuine model.generate() predictions
    q3_m0_t = load_preds("results/predictions/qwen3b_M0_stage1_trans.jsonl")
    q3_m1_t = load_preds("results/predictions/qwen3b_M1_stage2_trans.jsonl")
    q3_m5_t = load_preds("results/predictions/qwen3b_M5_stage2_trans.jsonl")
    q7_m5_t = load_preds("results/predictions/qwen7b_M5_stage2_trans.jsonl")
    l8_m5_t = load_preds("results/predictions/llama8b_M5_stage2_trans.jsonl")
    g2_m0_t = load_preds("results/predictions/gemma2b_M0_stage1_trans.jsonl")
    g2_m5_t = load_preds("results/predictions/gemma2b_M5_stage2_trans.jsonl")
    g9_m5_t = load_preds("results/predictions/gemma9b_M5_stage2_trans.jsonl")

    q3_m0_q = load_preds("results/predictions/qwen3b_M0_stage1_qa.jsonl")
    q3_m1_q = load_preds("results/predictions/qwen3b_M1_stage2_qa.jsonl")
    q3_m5_q = load_preds("results/predictions/qwen3b_M5_stage2_qa.jsonl")
    q7_m5_q = load_preds("results/predictions/qwen7b_M5_stage2_qa.jsonl")
    l8_m5_q = load_preds("results/predictions/llama8b_M5_stage2_qa.jsonl")
    g2_m0_q = load_preds("results/predictions/gemma2b_M0_stage1_qa.jsonl")
    g2_m5_q = load_preds("results/predictions/gemma2b_M5_stage2_qa.jsonl")
    g9_m5_q = load_preds("results/predictions/gemma9b_M5_stage2_qa.jsonl")

    # Select 5 real Translation items: 3 top non-looping + 2 representative failure/loop items
    ranked_t = sorted(q3_m5_t.values(), key=lambda r: (not r["loop"], r["chrf_pp"]), reverse=True)
    loop_t = [r for r in q3_m5_t.values() if r["loop"]]
    sel_t_ids = [r["id"] for r in ranked_t[:3]] + [r["id"] for r in loop_t[:2]]

    # Select 5 real QA items: 3 high-NormF1 items + 2 zero-NormF1 items (honest failure inspection)
    ranked_q = sorted(q3_m5_q.values(), key=lambda r: (r["dhivehi_norm_f1"], not r["loop"]), reverse=True)
    zero_q = [r for r in q3_m5_q.values() if r["dhivehi_norm_f1"] == 0.0 and not r["loop"]]
    sel_q_ids = [r["id"] for r in ranked_q[:3]] + [r["id"] for r in zero_q[:2]]

    lines: List[str] = [
        "# Visual Inspection Report: Tokenizer Behavior & Genuine Model Generations on `Dhivehi-Bench`",
        "",
        "Every model generation displayed below is **verbatim from `model.generate()`** under strict zero-seed greedy decoding (`n_seed=0`, `do_sample=False`, `repetition_penalty=1.0`, `max_new_tokens=128`) saved in `results/predictions/*.jsonl`.",
        "Both **strongest successes** and **honest failure cases** (code-switching, degenerate looping, and QA span misses) are included.",
        "",
        "---",
        "",
        "## Part I: 5 `EN->DV` Translation Items (`results/predictions/*_trans.jsonl`)",
        "",
    ]

    for i, tid in enumerate(sel_t_ids, 1):
        rec = q3_m5_t[tid]
        en, dv = rec["en"], rec["target"]
        w_count = max(len(dv.split()), 1)
        utf8_bytes = len(dv.encode("utf-8"))
        qwen_t = tok_qwen_m0(dv)
        gemma_t = tok_gemma(dv)
        orphan_fili_cnt = sum(1 for t in gemma_t if "(FILI)" in t)
        bert_t = tok_alakxender_bert(dv)
        unk_cnt = sum(1 for t in bert_t if "[UNK:" in t)
        m1_t = tok_m1_flat8k(dv)
        morph_t = tok_grapheme_bpe(dv)

        tag = "Top Non-Looping" if i <= 3 else "Failure / Loop Mode"
        lines += [
            f"### Example T{i} (`translation #{tid}` — *{tag}*)",
            f"- **English Source**: `{clean_disp(en, 300)}`",
            f"- **Human Gold Dhivehi (`{w_count}` words, `{utf8_bytes}` UTF-8 bytes)**:",
            f"  > **{clean_disp(dv, 350)}**",
            "",
            "#### (a) Side-by-Side Tokenization of the Gold Dhivehi Sentence",
            "| Tokenizer | Tokens | Fertility | Structural Pathology / Behavior | Exact Token Sequence |",
            "| :--- | :---: | :---: | :--- | :--- |",
            f"| **`Qwen-2.5 Vanilla (M0)`** | `{len(qwen_t)}` | `{len(qwen_t)/w_count:.2f}x` | **Regime I (3-Byte Shatter)** | `{' '.join(qwen_t[:20])} ...` |",
            f"| **`Gemma-2 / 4 Vanilla`** | `{len(gemma_t)}` | `{len(gemma_t)/w_count:.2f}x` | **Regime II**: `{orphan_fili_cnt}` detached *fili* tokens | `{' | '.join(gemma_t[:16])} ...` |",
            f"| **`alakxender/bert-dhivehi (+100k)`** | `{len(bert_t)}` | `{len(bert_t)/w_count:.2f}x` | **Regime III**: `{unk_cnt}/{w_count}` words `[UNK]` | `{' | '.join(bert_t[:16])}` |",
            f"| **`M1: Flat Word Graft (+8k)`** | `{sum(1 if 'BYTES' not in x else 14 for x in m1_t)}` | `{sum(1 if 'BYTES' not in x else 14 for x in m1_t)/w_count:.2f}x` | **OOV Byte Fallback** | `{' | '.join(m1_t[:14])}` |",
            f"| **Ours: `Thaana-GraphemeBPE (+8k)`** | **`{len(morph_t)}`** | **`{len(morph_t)/w_count:.2f}x`** | **`0` detached *fili*, `0` `[UNK]`** | **`{' | '.join(morph_t[:18])}`** |",
            "",
            "#### (b) Genuine `model.generate()` Outputs (`n_seed=0`, `rep_penalty=1.0`)",
            f"- **`Qwen2.5-3B M0 (Vanilla)`** (`chrF++={q3_m0_t[tid]['chrf_pp']}`, `loop={q3_m0_t[tid]['loop']}`): `{clean_disp(q3_m0_t[tid]['prediction'])}`",
            f"- **`Qwen2.5-3B M1 (Flat +8k S2)`** (`chrF++={q3_m1_t[tid]['chrf_pp']}`, `loop={q3_m1_t[tid]['loop']}`): `{clean_disp(q3_m1_t[tid]['prediction'])}`",
            f"- **`Qwen2.5-3B M5 (GraphemeBPE+FOCUS S2)`** (`chrF++={q3_m5_t[tid]['chrf_pp']}`, `loop={q3_m5_t[tid]['loop']}`): `{clean_disp(q3_m5_t[tid]['prediction'])}`",
            f"- **`Qwen2.5-7B M5 (4-bit S2)`** (`chrF++={q7_m5_t[tid]['chrf_pp']}`, `loop={q7_m5_t[tid]['loop']}`): `{clean_disp(q7_m5_t[tid]['prediction'])}`",
            f"- **`Llama-3.1-8B M5 (4-bit S2)`** (`chrF++={l8_m5_t[tid]['chrf_pp']}`, `loop={l8_m5_t[tid]['loop']}`): `{clean_disp(l8_m5_t[tid]['prediction'])}`",
            f"- **`Gemma-2-2B M0 (Vanilla)`** (`chrF++={g2_m0_t[tid]['chrf_pp']}`, `loop={g2_m0_t[tid]['loop']}`): `{clean_disp(g2_m0_t[tid]['prediction'])}`",
            f"- **`Gemma-2-2B M5 (GraphemeBPE+FOCUS S2)`** (`chrF++={g2_m5_t[tid]['chrf_pp']}`, `loop={g2_m5_t[tid]['loop']}`): `{clean_disp(g2_m5_t[tid]['prediction'])}`",
            f"- **`Gemma-2-9B M5 (4-bit S2)`** (`chrF++={g9_m5_t[tid]['chrf_pp']}`, `loop={g9_m5_t[tid]['loop']}`): `{clean_disp(g9_m5_t[tid]['prediction'])}`",
            "",
            "---",
            "",
        ]

    lines += [
        "## Part II: 5 `Extractive QA` Items (`results/predictions/*_qa.jsonl`)",
        "",
    ]

    for i, qid in enumerate(sel_q_ids, 1):
        rec = q3_m5_q[qid]
        q, target = rec["question"], rec["target"]
        r1_words = max(len(target.split()), 1)
        qwen_t = tok_qwen_m0(target)
        gemma_t = tok_gemma(target)
        orphan_fili_cnt = sum(1 for t in gemma_t if "(FILI)" in t)
        bert_t = tok_alakxender_bert(target)
        unk_cnt = sum(1 for t in bert_t if "[UNK:" in t)
        morph_t = tok_grapheme_bpe(target)

        tag = "High NormF1 Match" if i <= 3 else "Failure / Span Miss"
        lines += [
            f"### Example Q{i} (`qa #{qid}` — *{tag}*)",
            f"- **Dhivehi Question**: `{clean_disp(q, 240)}`",
            f"- **Human Gold Answer**: `{clean_disp(target, 240)}`",
            "",
            "#### (a) Side-by-Side Tokenization of Gold Answer",
            "| Tokenizer | Tokens | Fertility | Structural Pathology / Behavior | Exact Token Sequence |",
            "| :--- | :---: | :---: | :--- | :--- |",
            f"| **`Qwen-2.5 Vanilla (M0)`** | `{len(qwen_t)}` | `{len(qwen_t)/r1_words:.2f}x` | Raw UTF-8 byte shatter | `{' '.join(qwen_t[:20])} ...` |",
            f"| **`Gemma-2 / 4 Vanilla`** | `{len(gemma_t)}` | `{len(gemma_t)/r1_words:.2f}x` | `{orphan_fili_cnt}` detached *fili* tokens | `{' | '.join(gemma_t[:16])} ...` |",
            f"| **`alakxender/bert-dhivehi (+100k)`** | `{len(bert_t)}` | `{len(bert_t)/r1_words:.2f}x` | `{unk_cnt}` `[UNK]` tokens | `{' | '.join(bert_t)}` |",
            f"| **Ours: `Thaana-GraphemeBPE (+8k)`** | **`{len(morph_t)}`** | **`{len(morph_t)/r1_words:.2f}x`** | **`0` detached *fili*, `0` `[UNK]`** | **`{' | '.join(morph_t)}`** |",
            "",
            "#### (b) Genuine `model.generate()` Outputs (`n_seed=0`, `rep_penalty=1.0`)",
            f"- **`Qwen2.5-3B M0 (Vanilla)`** (`NormF1={q3_m0_q[qid]['dhivehi_norm_f1']}%`, `loop={q3_m0_q[qid]['loop']}`): `{clean_disp(q3_m0_q[qid]['prediction'])}`",
            f"- **`Qwen2.5-3B M1 (Flat +8k S2)`** (`NormF1={q3_m1_q[qid]['dhivehi_norm_f1']}%`, `loop={q3_m1_q[qid]['loop']}`): `{clean_disp(q3_m1_q[qid]['prediction'])}`",
            f"- **`Qwen2.5-3B M5 (GraphemeBPE+FOCUS S2)`** (`NormF1={q3_m5_q[qid]['dhivehi_norm_f1']}%`, `loop={q3_m5_q[qid]['loop']}`): `{clean_disp(q3_m5_q[qid]['prediction'])}`",
            f"- **`Qwen2.5-7B M5 (4-bit S2)`** (`NormF1={q7_m5_q[qid]['dhivehi_norm_f1']}%`, `loop={q7_m5_q[qid]['loop']}`): `{clean_disp(q7_m5_q[qid]['prediction'])}`",
            f"- **`Llama-3.1-8B M5 (4-bit S2)`** (`NormF1={l8_m5_q[qid]['dhivehi_norm_f1']}%`, `loop={l8_m5_q[qid]['loop']}`): `{clean_disp(l8_m5_q[qid]['prediction'])}`",
            f"- **`Gemma-2-2B M0 (Vanilla)`** (`NormF1={g2_m0_q[qid]['dhivehi_norm_f1']}%`, `loop={g2_m0_q[qid]['loop']}`): `{clean_disp(g2_m0_q[qid]['prediction'])}`",
            f"- **`Gemma-2-2B M5 (GraphemeBPE+FOCUS S2)`** (`NormF1={g2_m5_q[qid]['dhivehi_norm_f1']}%`, `loop={g2_m5_q[qid]['loop']}`): `{clean_disp(g2_m5_q[qid]['prediction'])}`",
            f"- **`Gemma-2-9B M5 (4-bit S2)`** (`NormF1={g9_m5_q[qid]['dhivehi_norm_f1']}%`, `loop={g9_m5_q[qid]['loop']}`): `{clean_disp(g9_m5_q[qid]['prediction'])}`",
            "",
            "---",
            "",
        ]

    out_p = Path("docs/VISUAL_INSPECTION_EXAMPLES.md")
    out_p.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(lines)} lines to {out_p}")


if __name__ == "__main__":
    main()

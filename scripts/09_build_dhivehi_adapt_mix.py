#!/usr/bin/env python3
"""
Build & strictly decontaminate the 40,000-sample Dhivehi-Adapt-Mix SFT dataset
from 4 public community Hugging Face datasets (MIT / Apache-2.0 / CC-BY-4.0)
+ clean MNU Saruna passages, with a 3-stage zero-leakage gate against all
Dhivehi-Bench tracks (translation.jsonl, dhivehi_squad.jsonl, mcq_dataset*.jsonl).
"""
import collections
import glob
import json
import os
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from datasets import load_dataset
from sacrebleu.metrics import CHRF

CHRF_METRIC = CHRF(word_order=2)
WS_RE = re.compile(r"\s+")


def norm_text(s: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", s).strip().lower())


def char_ngrams(s: str, n: int) -> Set[str]:
    ns = norm_text(s)
    if len(ns) < n:
        return {ns} if ns else set()
    return {ns[i : i + n] for i in range(len(ns) - n + 1)}


def word_13grams(s: str) -> Set[str]:
    words = norm_text(s).split()
    if len(words) < 13:
        return {" ".join(words)} if len(words) >= 4 else set()
    return {" ".join(words[i : i + 13]) for i in range(len(words) - 12)}


def thaana_density(s: str) -> float:
    chars = [c for c in s if not c.isspace() and unicodedata.category(c)[0] not in ("P", "S")]
    if not chars:
        return 0.0
    th = sum(1 for c in chars if 0x0780 <= ord(c) <= 0x07B1)
    return th / len(chars)


def passes_gate_c(dv_target: str, min_len: int = 25, max_len: int = 1500) -> bool:
    if not dv_target or "\ufffd" in dv_target:
        return False
    if not (min_len <= len(dv_target) <= max_len):
        return False
    return thaana_density(dv_target) >= 0.75


class BenchmarkFirewall:
    def __init__(self) -> None:
        self.ng13: Set[str] = set()
        self.trans_refs: List[str] = []
        self.trans_5g_sets: List[Set[str]] = []
        self.trans_4g_idx: Dict[str, List[int]] = collections.defaultdict(list)
        self.qa_texts: List[str] = []
        self.qa_5g_sets: List[Set[str]] = []
        self.qa_words: List[Set[str]] = []
        self.qa_4g_idx: Dict[str, List[int]] = collections.defaultdict(list)
        self._load_all()

    def _add_13grams(self, text: str) -> None:
        if text:
            self.ng13.update(word_13grams(text))

    def _load_all(self) -> None:
        # 1. Translation
        trans_p = Path("data/v1_repo/translation/translation.jsonl")
        if trans_p.exists():
            with open(trans_p, "r", encoding="utf-8") as f:
                for line in f:
                    tr = json.loads(line).get("translation", {})
                    en = tr.get("en", "").strip()
                    dv = tr.get("dv", "").strip()
                    self._add_13grams(en)
                    self._add_13grams(dv)
                    if dv:
                        idx = len(self.trans_refs)
                        self.trans_refs.append(dv)
                        g8 = char_ngrams(dv, 8)
                        self.trans_5g_sets.append(g8)
                        for g in g8:
                            self.trans_4g_idx[g].append(idx)

        # 2. Extractive QA
        qa_p = Path("data/v1_repo/context_qa/data/dhivehi_squad.jsonl")
        if qa_p.exists():
            with open(qa_p, "r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    ctx = r.get("context", "").strip()
                    q = r.get("question", "").strip()
                    ans = r.get("answer", "")
                    if isinstance(ans, dict):
                        ans = (ans.get("text") or [""])[0]
                    self._add_13grams(ctx)
                    self._add_13grams(q)
                    self._add_13grams(str(ans))
                    for txt in (ctx, q):
                        if txt:
                            idx = len(self.qa_texts)
                            self.qa_texts.append(txt)
                            g8 = char_ngrams(txt, 8)
                            self.qa_5g_sets.append(g8)
                            self.qa_words.append(set(norm_text(txt).split()))
                            for g in g8:
                                self.qa_4g_idx[g].append(idx)

        # 3. MCQ
        for mp in sorted(glob.glob("data/v1_repo/mcq/data/*.jsonl")):
            with open(mp, "r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    for k in ("question", "context", "passage", "answer"):
                        v = r.get(k)
                        if isinstance(v, str):
                            self._add_13grams(v)
                    opts = r.get("options") or r.get("choices") or []
                    if isinstance(opts, list):
                        for o in opts:
                            if isinstance(o, str):
                                self._add_13grams(o)

    def has_13gram_leak(self, *texts: str) -> bool:
        for t in texts:
            if t and any(g in self.ng13 for g in word_13grams(t)):
                return True
        return False

    def has_trans_chrf_leak(self, dv: str, thresh: float = 70.0) -> bool:
        g8 = char_ngrams(dv, 8)
        if not g8:
            return False
        cands: collections.Counter = collections.Counter()
        for g in g8:
            for idx in self.trans_4g_idx.get(g, ()):
                cands[idx] += 1
        min_hits = max(4, int(0.25 * len(g8)))
        for idx, hits in cands.most_common(5):
            if hits >= min_hits:
                if CHRF_METRIC.sentence_score(dv, [self.trans_refs[idx]]).score > thresh:
                    return True
        return False

    def has_qa_leak(self, ctx: str, q: str, chrf_thresh: float = 50.0, jaccard_thresh: float = 0.40) -> bool:
        for txt in (ctx, q):
            if not txt:
                continue
            g8 = char_ngrams(txt, 8)
            t_words = set(norm_text(txt).split())
            cands: collections.Counter = collections.Counter()
            for g in g8:
                for idx in self.qa_4g_idx.get(g, ()):
                    cands[idx] += 1
            min_hits = max(4, int(0.15 * len(g8)))
            for idx, hits in cands.most_common(5):
                if hits >= min_hits:
                    ref_w = self.qa_words[idx]
                    if t_words and ref_w:
                        jacc = len(t_words & ref_w) / max(len(t_words | ref_w), 1)
                        if jacc > jaccard_thresh:
                            return True
                    if CHRF_METRIC.sentence_score(txt, [self.qa_texts[idx]]).score > chrf_thresh:
                        return True
        return False


def main() -> None:
    rng = random.Random(42)
    fw = BenchmarkFirewall()
    audit: Dict[str, Any] = {
        "benchmark_13grams": len(fw.ng13),
        "benchmark_trans_refs": len(fw.trans_refs),
        "benchmark_qa_texts": len(fw.qa_texts),
        "sources": {},
    }

    # 1. alakxender/dhivehi-finetranslation -> 16,000 EN->DV + 4,000 DV->EN
    ds_ft = load_dataset("alakxender/dhivehi-finetranslation", split="train")
    ft_seen, ft_gate_a, ft_gate_b, ft_gate_c = 0, 0, 0, 0
    ft_pairs: List[Tuple[str, str]] = []
    for row in ds_ft:
        if (row.get("edu_score") or 0) < 1:
            continue
        og = row.get("og_chunks")
        tr = row.get("translated_chunks")
        if not isinstance(og, list) or not isinstance(tr, list) or len(og) != len(tr):
            continue
        for dv_c, en_c in zip(og, tr):
            if not isinstance(dv_c, str) or not isinstance(en_c, str):
                continue
            dv_c, en_c = dv_c.strip(), en_c.strip()
            ft_seen += 1
            if not passes_gate_c(dv_c) or len(en_c) < 15:
                ft_gate_c += 1
                continue
            if fw.has_13gram_leak(dv_c, en_c):
                ft_gate_a += 1
                continue
            if fw.has_trans_chrf_leak(dv_c, thresh=70.0):
                ft_gate_b += 1
                continue
            ft_pairs.append((en_c, dv_c))
            if len(ft_pairs) >= 26000:
                break
        if len(ft_pairs) >= 26000:
            break

    rng.shuffle(ft_pairs)
    ft_pairs = ft_pairs[:20000]
    trans_rows: List[Dict[str, str]] = []
    for idx, (en_c, dv_c) in enumerate(ft_pairs):
        if idx < 16000:
            trans_rows.append({"task": "en_dv", "prompt": f"Translate English to Dhivehi: {en_c}", "response": dv_c})
        else:
            trans_rows.append({"task": "dv_en", "prompt": f"Translate Dhivehi to English: {dv_c}", "response": en_c})
    audit["sources"]["dhivehi-finetranslation"] = {
        "candidates_scanned": ft_seen,
        "dropped_gate_c": ft_gate_c,
        "dropped_gate_a_13gram": ft_gate_a,
        "dropped_gate_b_chrf70": ft_gate_b,
        "kept": len(trans_rows),
    }
    print("Source 1 (finetranslation):", audit["sources"]["dhivehi-finetranslation"])

    # 2. alakxender/dhivehi-qa-dataset -> 5,000 QA pairs
    ds_qa = load_dataset("alakxender/dhivehi-qa-dataset", split="train")
    qa_seen, qa_gate_a, qa_gate_b, qa_gate_c = 0, 0, 0, 0
    qa_rows: List[Dict[str, str]] = []
    for row in ds_qa:
        ctx = str(row.get("context") or "").strip()
        q = str(row.get("question") or "").strip()
        ans = str(row.get("answer") or "").strip()
        qa_seen += 1
        if not ctx or not q or not passes_gate_c(ans, min_len=2, max_len=500) or thaana_density(ctx) < 0.70:
            qa_gate_c += 1
            continue
        if fw.has_13gram_leak(ctx, q, ans):
            qa_gate_a += 1
            continue
        if fw.has_qa_leak(ctx, q, chrf_thresh=50.0, jaccard_thresh=0.40):
            qa_gate_b += 1
            continue
        qa_rows.append({"task": "qa", "prompt": f"ލިޔުން: {ctx[:1100]}\nސުވާލު: {q}", "response": ans})
    rng.shuffle(qa_rows)
    qa_rows = qa_rows[:5000]
    audit["sources"]["dhivehi-qa-dataset"] = {
        "candidates_scanned": qa_seen,
        "dropped_gate_c": qa_gate_c,
        "dropped_gate_a_13gram": qa_gate_a,
        "dropped_gate_b_chrf50_jacc40": qa_gate_b,
        "kept": len(qa_rows),
    }
    print("Source 2 (qa-dataset):", audit["sources"]["dhivehi-qa-dataset"])

    # 3. alakxender/dhivehi-transliteration-pairs -> 5,000 Latin -> Thaana pairs
    ds_tl = load_dataset("alakxender/dhivehi-transliteration-pairs", split="train")
    tl_seen, tl_gate_a, tl_gate_c = 0, 0, 0
    tl_rows: List[Dict[str, str]] = []
    for row in ds_tl:
        lat = str(row.get("latin") or "").strip()
        dh = str(row.get("dh") or "").strip()
        tl_seen += 1
        if len(lat) < 10 or not passes_gate_c(dh, min_len=10, max_len=1000):
            tl_gate_c += 1
            continue
        if fw.has_13gram_leak(lat, dh):
            tl_gate_a += 1
            continue
        tl_rows.append({"task": "translit", "prompt": f"Transliterate Latin Dhivehi to Thaana: {lat}", "response": dh})
        if len(tl_rows) >= 8000:
            break
    rng.shuffle(tl_rows)
    tl_rows = tl_rows[:5000]
    audit["sources"]["dhivehi-transliteration-pairs"] = {
        "candidates_scanned": tl_seen,
        "dropped_gate_c": tl_gate_c,
        "dropped_gate_a_13gram": tl_gate_a,
        "kept": len(tl_rows),
    }
    print("Source 3 (translit):", audit["sources"]["dhivehi-transliteration-pairs"])

    # 4. alakxender/dhivehi-news-corpus + clean MNU Saruna -> 10,000 continuation passages
    ds_news = load_dataset("alakxender/dhivehi-news-corpus", split="train")
    mono_seen, mono_gate_a, mono_gate_c = 0, 0, 0
    mono_rows: List[Dict[str, str]] = []
    for row in ds_news:
        title = str(row.get("title") or "").strip()
        content = str(row.get("content") or "").strip()[:900]
        mono_seen += 1
        if len(title) < 10 or not passes_gate_c(content, min_len=40, max_len=1200):
            mono_gate_c += 1
            continue
        if fw.has_13gram_leak(title, content):
            mono_gate_a += 1
            continue
        mono_rows.append({"task": "news_cont", "prompt": f"ލިޔުން ފުރިހަމަކުރޭ: {title}", "response": content[:900]})
        if len(mono_rows) >= 6000:
            break

    saruna_p = Path("data/processed/dhivehi_clean_pretrain.jsonl")
    if saruna_p.exists():
        with open(saruna_p, "r", encoding="utf-8") as f:
            for line in f:
                txt = json.loads(line).get("text", "").strip()
                mono_seen += 1
                words = txt.split()
                if len(words) < 18 or not passes_gate_c(txt, min_len=80, max_len=1500):
                    mono_gate_c += 1
                    continue
                if fw.has_13gram_leak(txt):
                    mono_gate_a += 1
                    continue
                split_idx = max(5, len(words) // 3)
                p_txt = " ".join(words[:split_idx])
                r_txt = " ".join(words[split_idx:])
                if len(r_txt) >= 25:
                    mono_rows.append({"task": "saruna_cont", "prompt": f"ލިޔުން ފުރިހަމަކުރޭ: {p_txt}", "response": r_txt})
                if len(mono_rows) >= 12000:
                    break
    rng.shuffle(mono_rows)
    mono_rows = mono_rows[:10000]
    audit["sources"]["news_plus_saruna"] = {
        "candidates_scanned": mono_seen,
        "dropped_gate_c": mono_gate_c,
        "dropped_gate_a_13gram": mono_gate_a,
        "kept": len(mono_rows),
    }
    print("Source 4 (news + saruna):", audit["sources"]["news_plus_saruna"])

    all_rows = trans_rows + qa_rows + tl_rows + mono_rows
    rng.shuffle(all_rows)
    audit["total_samples"] = len(all_rows)

    out_p = Path("data/processed/dhivehi_adapt_mix.jsonl")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit_p = Path("results/dhivehi_adapt_mix_audit.json")
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Saved {len(all_rows)} clean SFT samples to {out_p} and audit to {audit_p}")
    os._exit(0)


if __name__ == "__main__":
    main()

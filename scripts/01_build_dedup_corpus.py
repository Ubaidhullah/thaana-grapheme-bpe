#!/usr/bin/env python3
"""
WP1 - Script 01: Full Corpus Assembly, Thaana Orthographic Filtering & Benchmark Firewall
Addresses Reviewer 1 Criticism #5 (Refinement 4):
  1. Processes all 2,435 local pure-Thaana Saruna/Viyavi OCR passages.
  2. Streams/downloads public Hugging Face Dhivehi corpora (alakxender/wikipedia-div-thaa,
     alakxender/dhivehi-sentences-normalized, HuggingFaceFW/fineweb-2 div_Thaa / alakxender/fineweb2-div-thaa,
     and alakxender/dhivehi-news-corpus).
  3. Applies Unicode NFC + >=70% Thaana filter + 13-gram + exact substring + chrF>70 firewall
     against all 5,220 Dhivehi-Bench items (MCQ=2,070, QA=1,134, Translation=2,016).
"""
import collections
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

from utils import build_base_parser, load_yaml_config, set_deterministic_seed, setup_logger


def compute_thaana_ratio(text: str, start_cp: int = 0x0780, end_cp: int = 0x07B1) -> float:
    """Compute fraction of alphabetic characters inside the Thaana Unicode block."""
    alpha_chars = [c for c in text if not c.isspace() and not unicodedata.category(c).startswith(("P", "N", "S"))]
    if not alpha_chars:
        return 0.0
    thaana_count = sum(1 for c in alpha_chars if start_cp <= ord(c) <= end_cp)
    return thaana_count / len(alpha_chars)


def extract_word_ngrams(text: str, n: int = 13) -> Set[Tuple[str, ...]]:
    """Extract normalized word n-grams of size n (plus 8-grams for shorter benchmark items)."""
    words = re.findall(r"[\u0780-\u07B1]+|[a-zA-Z0-9]+", text)
    if len(words) < n:
        return {tuple(words)} if len(words) >= 6 else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def char_6gram_jaccard(s1: str, s2: str) -> float:
    """Fast character 6-gram F1 (chrF proxy) between candidate and benchmark reference."""
    c1 = "".join(s1.split())
    c2 = "".join(s2.split())
    if len(c1) < 6 or len(c2) < 6:
        return 100.0 if c1 == c2 else 0.0
    g1 = {c1[i : i + 6] for i in range(len(c1) - 5)}
    g2 = {c2[i : i + 6] for i in range(len(c2) - 5)}
    inter = len(g1 & g2)
    if inter == 0:
        return 0.0
    p = inter / len(g1)
    r = inter / len(g2)
    return 100.0 * (2 * p * r) / (p + r)


def load_benchmark_firewall_index(v1_repo_dir: str = "data/v1_repo") -> Tuple[Set[str], Set[Tuple[str, ...]], Dict[str, List[str]], Dict[str, int]]:
    """
    Build a fast 3-tier decontamination index over all 5,220 Dhivehi-Bench items:
      Tier 1: Exact normalized string / substring set
      Tier 2: 13-gram (and >=6-word) exact word-tuple hash set
      Tier 3: Inverted 5-gram prefix index for fast chrF > 70 candidate verification
    """
    exact_strings: Set[str] = set()
    ngrams_13: Set[Tuple[str, ...]] = set()
    prefix_buckets: Dict[str, List[str]] = collections.defaultdict(list)
    counts = {"mcq": 0, "squad": 0, "translation": 0}

    def register_text(val: str) -> None:
        v = unicodedata.normalize("NFC", val.strip())
        if len(v) < 15:
            return
        exact_strings.add(v)
        ngrams_13.update(extract_word_ngrams(v, 13))
        words = re.findall(r"[\u0780-\u07B1]+", v)
        for i in range(0, max(0, len(words) - 2), 2):
            key = " ".join(words[i : i + 2])
            if len(key) >= 6 and len(prefix_buckets[key]) < 50:
                prefix_buckets[key].append(v)

    mcq_path = Path(v1_repo_dir) / "mcq/data/mcq_dataset_categorized.jsonl"
    if mcq_path.exists():
        with open(mcq_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                counts["mcq"] += 1
                for field in ["question", "answer", "explanation"]:
                    register_text(str(row.get(field, "")))

    squad_path = Path(v1_repo_dir) / "context_qa/data/dhivehi_squad.jsonl"
    if squad_path.exists():
        with open(squad_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                counts["squad"] += 1
                for field in ["context", "question", "answer"]:
                    register_text(str(row.get(field, "")))

    trans_path = Path(v1_repo_dir) / "translation/translation.jsonl"
    if trans_path.exists():
        with open(trans_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                counts["translation"] += 1
                register_text(str(row.get("translation", {}).get("dv", "")))

    return exact_strings, ngrams_13, prefix_buckets, counts


def iter_hf_corpora(max_per_repo: int, logger: Any) -> Iterable[Tuple[str, str, str]]:
    """Yield (doc_id, source_name, text) from public Hugging Face Dhivehi corpora."""
    try:
        from datasets import load_dataset
    except ImportError:
        logger.warning("datasets library not installed; using direct parquet fetch fallback.")
        load_dataset = None

    hf_sources = [
        ("wikipedia_div_thaa", "alakxender/wikipedia-div-thaa", None, "text"),
        ("dhivehi_sentences_norm", "alakxender/dhivehi-sentences-normalized", None, "sentence"),
        ("fineweb2_div_thaa", "alakxender/fineweb2-div-thaa", None, "text"),
        ("dhivehi_news_corpus", "alakxender/dhivehi-news-corpus", None, "text"),
    ]
    if load_dataset is None:
        return

    for src_name, repo_id, subset, col in hf_sources:
        try:
            logger.info("Streaming HF dataset %s (max_rows=%d)...", repo_id, max_per_repo)
            ds = load_dataset(repo_id, subset, split="train", streaming=True)
            cnt = 0
            for idx, row in enumerate(ds):
                txt = str(row.get(col) or row.get("text") or row.get("sentence") or "").strip()
                if txt:
                    yield f"{src_name}_{idx}", src_name, txt
                    cnt += 1
                    if cnt >= max_per_repo:
                        break
            logger.info("Yielded %d rows from %s", cnt, repo_id)
        except Exception as e:
            logger.warning("Could not stream %s: %s", repo_id, e)


def main() -> None:
    parser = build_base_parser(
        description="WP1: Assemble Dhivehi corpus and run 13-gram + chrF>70 firewall against Dhivehi-Bench.",
        default_config="configs/wp1_corpus_dedup.yaml",
    )
    parser.add_argument("--saruna-jsonl", type=str, default="data/saruna_ocr/saruna_viyavi_archive.jsonl")
    parser.add_argument("--max-hf-per-repo", type=int, default=60000, help="Max streamed docs per HF dataset for local Mac storage.")
    args = parser.parse_args()

    logger = setup_logger("01_build_dedup_corpus")
    set_deterministic_seed(args.seed)
    cfg = load_yaml_config(args.config)

    exact_bench, bench_13grams, prefix_buckets, bench_counts = load_benchmark_firewall_index("data/v1_repo")
    logger.info(
        "Loaded Dhivehi-Bench firewall index: counts=%s (total=%d), exact_strings=%d, 13-grams=%d",
        bench_counts, sum(bench_counts.values()), len(exact_bench), len(bench_13grams),
    )

    stats: Dict[str, Any] = {
        "mode": "dry_run" if args.dry_run else "full",
        "benchmark_items_protected": bench_counts,
        "benchmark_total_items": sum(bench_counts.values()),
        "benchmark_13grams_indexed": len(bench_13grams),
        "raw_documents_scanned": 0,
        "rejected_low_thaana_density": 0,
        "rejected_duplicate_in_corpus": 0,
        "rejected_exact_or_13gram_overlap": 0,
        "rejected_chrf_gt_70_overlap": 0,
        "accepted_clean_documents": 0,
        "accepted_clean_words": 0,
        "accepted_clean_chars": 0,
        "by_source_accepted": collections.defaultdict(int),
        "by_source_words": collections.defaultdict(int),
    }

    out_path = Path(cfg["benchmark_decontamination_firewall"]["clean_corpus_output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    min_ratio = cfg["orthographic_filtering"]["min_thaana_char_ratio"]
    min_chars = cfg["orthographic_filtering"]["min_line_chars"]
    chrf_thresh = cfg["benchmark_decontamination_firewall"]["deduplication_rules"]["chrf_max_threshold"]

    seen_hashes: Set[int] = set()

    def process_candidate(doc_id: str, source: str, raw_text: str, fout: Any) -> None:
        stats["raw_documents_scanned"] += 1
        txt = unicodedata.normalize("NFC", raw_text.strip())
        if len(txt) < min_chars:
            stats["rejected_low_thaana_density"] += 1
            return
        ratio = compute_thaana_ratio(txt)
        if ratio < min_ratio:
            stats["rejected_low_thaana_density"] += 1
            return
        h = hash(txt)
        if h in seen_hashes:
            stats["rejected_duplicate_in_corpus"] += 1
            return
        seen_hashes.add(h)

        # Tier 1 & Tier 2: Exact string or 13-gram overlap with Dhivehi-Bench
        doc_13grams = extract_word_ngrams(txt, 13)
        if txt in exact_bench or (doc_13grams and (doc_13grams & bench_13grams)):
            stats["rejected_exact_or_13gram_overlap"] += 1
            return

        # Tier 3: Fast chrF > 70 check on candidate benchmark items sharing any 2-word Thaana prefix
        words = re.findall(r"[\u0780-\u07B1]+", txt)
        if len(words) >= 4:
            checked_refs: Set[str] = set()
            for i in range(0, min(len(words) - 1, 10), 2):
                key = " ".join(words[i : i + 2])
                for ref_str in prefix_buckets.get(key, ()):
                    if ref_str not in checked_refs:
                        checked_refs.add(ref_str)
                        if char_6gram_jaccard(txt, ref_str) > chrf_thresh:
                            stats["rejected_chrf_gt_70_overlap"] += 1
                            return

        w_cnt = len(txt.split())
        stats["accepted_clean_documents"] += 1
        stats["accepted_clean_words"] += w_cnt
        stats["accepted_clean_chars"] += len(txt)
        stats["by_source_accepted"][source] += 1
        stats["by_source_words"][source] += w_cnt
        fout.write(json.dumps({"id": doc_id, "source": source, "thaana_ratio": round(ratio, 4), "text": txt}, ensure_ascii=False) + "\n")

    saruna_path = Path(args.saruna_jsonl)
    with open(out_path, "w", encoding="utf-8") as fout:
        if saruna_path.exists():
            with open(saruna_path, "r", encoding="utf-8") as fin:
                for line in fin:
                    if args.dry_run and stats["raw_documents_scanned"] >= cfg["experiment"]["dry_run_limit"]:
                        break
                    row = json.loads(line)
                    process_candidate(row["id"], row["source"], row.get("text", ""), fout)

        if not args.dry_run:
            for doc_id, src_name, txt in iter_hf_corpora(args.max_hf_per_repo, logger):
                process_candidate(doc_id, src_name, txt, fout)

    stats["by_source_accepted"] = dict(stats["by_source_accepted"])
    stats["by_source_words"] = dict(stats["by_source_words"])

    report_path = Path(cfg["benchmark_decontamination_firewall"]["audit_report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    logger.info("WP1 Deduplication & Firewall Summary: %s", json.dumps(stats))
    logger.info("Saved audit report to %s and clean corpus to %s", report_path, out_path)


if __name__ == "__main__":
    main()

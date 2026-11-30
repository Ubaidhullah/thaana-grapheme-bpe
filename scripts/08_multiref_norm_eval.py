#!/usr/bin/env python3
"""
WP5 - Script 08: Morpheme-Normalized QA F1 (Dhivehi-NormF1), Span Containment, chrF++ & Dual-Reference Gold QA Eval
Addresses Reviewer 1 Criticism #4 (Refinement 3):
  1. Computes Exact Surface F1, Morpheme-Normalized F1 (Dhivehi-NormF1), Normalized Span Containment
     (NormContainment = max(NormPrecision, NormRecall)), and Character/Word chrF++ across N=1,134 QA items.
  2. Combines gold_answers.json (Ref 1) and human_eval_hussein_aarif.json (Ref 2) into an instant
     Dual-Reference Human Gold QA Benchmark (n=99) where models are scored against both valid human spans:
     max(Metric(pred, ref_1), Metric(pred, ref_2)).
"""
import collections
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

from utils import build_base_parser, load_yaml_config, set_deterministic_seed, setup_logger


def exact_surface_tokens(text: str) -> List[str]:
    """Standard whitespace tokenization without morphological normalization."""
    return unicodedata.normalize("NFC", (text or "").strip()).split()


def normalize_dhivehi_morphemes(text: str, suffixes: List[str]) -> List[str]:
    """
    Morpheme-normalized Dhivehi tokenizer (Dhivehi-NormF1):
    1. Normalize Unicode NFC & strip zero-width joiners/non-joiners
    2. Strip punctuation, ASCII/Thaana quotes, hyphens, and parenthetical English glosses
    3. Iteratively strip productive agglutinative case/copula suffixes (-އެވެ, -ގައި, -އަށް, -ގެ, -އަކީ, -ތައް, -ން)
    """
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"[\u200B-\u200D\uFEFF]", "", text)
    text = re.sub(r"\([A-Za-z0-9\s,\-]+\)", " ", text)
    text = re.sub(r"[.,!?;:\"'“”‘’()\[\]—–\-؟،!]", " ", text)

    tokens = []
    ordered_sfx = sorted(suffixes, key=len, reverse=True)
    for raw_tok in text.split():
        tok = raw_tok.strip()
        if not tok:
            continue
        for _ in range(2):
            stripped = False
            for sfx in ordered_sfx:
                if tok.endswith(sfx) and len(tok) - len(sfx) >= 3:
                    tok = tok[: -len(sfx)]
                    stripped = True
                    break
            if not stripped:
                break
        if tok in ("އެވެ", "އަކީ"):
            continue
        tokens.append(tok)
    return tokens


def compute_f1_prec_rec(pred_toks: List[str], gold_toks: List[str]) -> Tuple[float, float, float]:
    """Compute bag-of-tokens F1, Precision, and Recall (0..100 scale)."""
    if not pred_toks or not gold_toks:
        val = 100.0 if pred_toks == gold_toks else 0.0
        return val, val, val
    common = collections.Counter(pred_toks) & collections.Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0
    prec = 100.0 * (num_same / len(pred_toks))
    rec = 100.0 * (num_same / len(gold_toks))
    f1 = (2 * prec * rec) / (prec + rec)
    return f1, prec, rec


def compute_chrf_pp(hyp: str, ref: str, char_order: int = 6, word_order: int = 2, beta: float = 2.0) -> float:
    """Compute sentence-level chrF++ (character n-grams 1..6 + word n-grams 1..2, beta=2)."""
    h_clean = unicodedata.normalize("NFC", (hyp or "").strip())
    r_clean = unicodedata.normalize("NFC", (ref or "").strip())
    h_chars = "".join(h_clean.split())
    r_chars = "".join(r_clean.split())
    if not h_chars or not r_chars:
        return 0.0

    total_f = 0.0
    total_orders = char_order + word_order

    for n in range(1, char_order + 1):
        if len(h_chars) >= n and len(r_chars) >= n:
            hc = collections.Counter(h_chars[i : i + n] for i in range(len(h_chars) - n + 1))
            rc = collections.Counter(r_chars[i : i + n] for i in range(len(r_chars) - n + 1))
            ov = sum((hc & rc).values())
            p = ov / sum(hc.values())
            r = ov / sum(rc.values())
            if p + r > 0:
                total_f += (1 + beta ** 2) * p * r / ((beta ** 2) * p + r)

    h_words = h_clean.split()
    r_words = r_clean.split()
    for wn in range(1, word_order + 1):
        if len(h_words) >= wn and len(r_words) >= wn:
            hw = collections.Counter(tuple(h_words[i : i + wn]) for i in range(len(h_words) - wn + 1))
            rw = collections.Counter(tuple(r_words[i : i + wn]) for i in range(len(r_words) - wn + 1))
            ov = sum((hw & rw).values())
            p = ov / sum(hw.values())
            r = ov / sum(rw.values())
            if p + r > 0:
                total_f += (1 + beta ** 2) * p * r / ((beta ** 2) * p + r)

    return 100.0 * (total_f / total_orders)


def score_single_item(pred: str, gold: str, suffixes: List[str]) -> Dict[str, float]:
    """Compute Exact Surface F1, Dhivehi-NormF1, NormContainment, and chrF++ for a single (pred, gold) pair."""
    p_exact = exact_surface_tokens(pred)
    g_exact = exact_surface_tokens(gold)
    exact_f1, _, _ = compute_f1_prec_rec(p_exact, g_exact)

    p_norm = normalize_dhivehi_morphemes(pred, suffixes)
    g_norm = normalize_dhivehi_morphemes(gold, suffixes)
    norm_f1, norm_prec, norm_rec = compute_f1_prec_rec(p_norm, g_norm)

    # Sliding window F1 when one span is a longer clause containing the shorter span
    if len(p_norm) > len(g_norm) > 0:
        w = len(g_norm)
        for i in range(len(p_norm) - w + 1):
            wf1, _, _ = compute_f1_prec_rec(p_norm[i : i + w], g_norm)
            if wf1 > norm_f1:
                norm_f1 = wf1
    elif len(g_norm) > len(p_norm) > 0:
        w = len(p_norm)
        for i in range(len(g_norm) - w + 1):
            wf1, _, _ = compute_f1_prec_rec(p_norm, g_norm[i : i + w])
            if wf1 > norm_f1:
                norm_f1 = wf1

    # Normalized Span Containment: max(NormPrecision, NormRecall)
    norm_containment = max(norm_prec, norm_rec, norm_f1)
    chrf_pp = compute_chrf_pp(pred, gold)

    return {
        "exact_f1": exact_f1,
        "norm_f1": norm_f1,
        "norm_containment": norm_containment,
        "chrf_pp": chrf_pp,
    }


def evaluate_single_ref(pairs: List[Tuple[str, str]], suffixes: List[str]) -> Dict[str, float]:
    """Aggregate metrics over single-reference (pred, gold) pairs."""
    agg = collections.defaultdict(float)
    for pred, gold in pairs:
        s = score_single_item(pred, gold, suffixes)
        for k, v in s.items():
            agg[k] += v
    n = max(len(pairs), 1)
    return {
        "n_items": len(pairs),
        "exact_surface_f1": round(agg["exact_f1"] / n, 2),
        "dhivehi_norm_f1": round(agg["norm_f1"] / n, 2),
        "norm_containment": round(agg["norm_containment"] / n, 2),
        "chrf_pp": round(agg["chrf_pp"] / n, 2),
    }


def evaluate_dual_ref(triples: List[Tuple[str, str, str]], suffixes: List[str]) -> Dict[str, float]:
    """Aggregate max(Metric(pred, ref1), Metric(pred, ref2)) over dual-reference QA triples."""
    agg = collections.defaultdict(float)
    for pred, ref1, ref2 in triples:
        s1 = score_single_item(pred, ref1, suffixes)
        s2 = score_single_item(pred, ref2, suffixes)
        for k in s1:
            agg[k] += max(s1[k], s2[k])
    n = max(len(triples), 1)
    return {
        "n_items": len(triples),
        "exact_surface_f1": round(agg["exact_f1"] / n, 2),
        "dhivehi_norm_f1": round(agg["norm_f1"] / n, 2),
        "norm_containment": round(agg["norm_containment"] / n, 2),
        "chrf_pp": round(agg["chrf_pp"] / n, 2),
    }


def main() -> None:
    parser = build_base_parser(
        description="WP5: Compute Exact F1, Dhivehi-NormF1, NormContainment, chrF++, and Dual-Reference QA (n=99).",
        default_config="configs/wp4_wp5_eval.yaml",
    )
    parser.add_argument("--predictions-dir", type=str, default="data/v1_predictions")
    parser.add_argument("--run-neural", action="store_true", help="Also compute neural E5 cosine similarity and multi-ref translation table.")
    args = parser.parse_args()

    logger = setup_logger("08_multiref_norm_eval")
    set_deterministic_seed(args.seed)
    cfg = load_yaml_config(args.config)
    suffixes = cfg["wp5_multiref_and_norm_eval"]["dhivehi_norm_f1"]["agglutinative_suffixes_to_strip"]

    pred_dir = Path(args.predictions_dir)
    report: Dict[str, Any] = {"single_ref_full_1134": {}, "dual_ref_gold_99": {}}

    # Load Human Expert Baseline (Hussain Arif, n=99) & Gold Answers (Ref 1 + Ref 2)
    human_path = pred_dir / "human_eval_hussein_aarif.json"
    gold_path = pred_dir / "gold_answers.json"
    dual_ref_by_question: Dict[str, Tuple[str, str]] = {}

    if human_path.exists() and gold_path.exists():
        with open(human_path, "r", encoding="utf-8") as fh, open(gold_path, "r", encoding="utf-8") as fg:
            h_data = json.load(fh)["qa_answers"]
            g_data = json.load(fg)["context_qa"]
        human_pairs = []
        for qid, g_obj in g_data.items():
            if qid in h_data and h_data[qid].strip():
                ref1 = g_obj["answer"].strip()
                ref2 = h_data[qid].strip()
                human_pairs.append((ref2, ref1))
                dual_ref_by_question[g_obj["question"].strip()] = (ref1, ref2)
        report["single_ref_full_1134"]["Human Expert (vs. Ref 1, n=99)"] = evaluate_single_ref(human_pairs, suffixes)
        logger.info("Human Expert (vs. Ref 1, n=99) -> %s", report["single_ref_full_1134"]["Human Expert (vs. Ref 1, n=99)"])

        # Also export the 99-item Dual-Reference QA Gold Set to data/annotation/dualref_qa_gold_99.jsonl
        dual_jsonl = Path("data/annotation/dualref_qa_gold_99.jsonl")
        dual_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(dual_jsonl, "w", encoding="utf-8") as f:
            for q_text, (r1, r2) in dual_ref_by_question.items():
                f.write(json.dumps({"question": q_text, "ref1_benchmark_gold": r1, "ref2_human_expert": r2}, ensure_ascii=False) + "\n")

    qa_files = [
        ("Gemma-4-31B-It", pred_dir / "squad_gemma4_full.json"),
        ("Llama-3.1-70B-Instruct", pred_dir / "squad_llama70b.json"),
        ("Qwen-2.5-72B-Instruct", pred_dir / "squad_qwen72b.json"),
        ("Gemma-2-27B-It", pred_dir / "squad_gemma27b.json"),
    ]

    for model_label, fpath in qa_files:
        if not fpath.exists():
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            rows = json.load(f)

        single_pairs = [(r.get("prediction", ""), r.get("target", "")) for r in rows]
        report["single_ref_full_1134"][model_label] = evaluate_single_ref(single_pairs, suffixes)

        dual_triples = []
        for r in rows:
            q_txt = r.get("question", "").strip()
            if q_txt in dual_ref_by_question:
                r1, r2 = dual_ref_by_question[q_txt]
                dual_triples.append((r.get("prediction", ""), r1, r2))
        report["dual_ref_gold_99"][model_label] = evaluate_dual_ref(dual_triples, suffixes)

        logger.info(
            "%s | Single-Ref (N=%d): ExactF1=%.2f%%, NormF1=%.2f%%, Containment=%.2f%%, chrF++=%.2f | Dual-Ref (n=%d): ExactF1=%.2f%%, NormF1=%.2f%%, Containment=%.2f%%, chrF++=%.2f",
            model_label,
            len(single_pairs),
            report["single_ref_full_1134"][model_label]["exact_surface_f1"],
            report["single_ref_full_1134"][model_label]["dhivehi_norm_f1"],
            report["single_ref_full_1134"][model_label]["norm_containment"],
            report["single_ref_full_1134"][model_label]["chrf_pp"],
            len(dual_triples),
            report["dual_ref_gold_99"][model_label]["exact_surface_f1"],
            report["dual_ref_gold_99"][model_label]["dhivehi_norm_f1"],
            report["dual_ref_gold_99"][model_label]["norm_containment"],
            report["dual_ref_gold_99"][model_label]["chrf_pp"],
        )

    out_json = Path("results/wp5_qa_normf1_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    tex_path = Path(cfg["outputs"]["normf1_qa_table_tex"])
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Auto-generated by scripts/08_multiref_norm_eval.py (WP5 Single-Ref & Dual-Ref QA Evaluation)\n")
        f.write("\\begin{table*}[t]\n\\centering\n\\small\n")
        f.write("\\caption{Extractive QA Evaluation on \\textsc{Dhivehi-Bench}: Single-Reference ($N=1,134$) and Dual-Reference Human Gold Subset ($n=99$) Comparing Exact Surface Token F1, Morpheme-Normalized \\texttt{Dhivehi-NormF1}, Normalized Span Containment, and \\texttt{chrF++}.}\n")
        f.write("\\label{tab:qa_normf1}\n")
        f.write("\\begin{tabular}{llccccc}\n\\toprule\n")
        f.write("Evaluation Track & Model / Evaluator & $N$ & Exact Surface F1 (\\%) & \\texttt{Dhivehi-NormF1} (\\%) & \\texttt{NormContainment} (\\%) & \\texttt{chrF++} \\\\\n\\midrule\n")
        for mlabel, m in report["single_ref_full_1134"].items():
            f.write(
                f"Single-Ref QA & {mlabel} & {m['n_items']} & "
                f"{m['exact_surface_f1']:.2f} & \\textbf{{{m['dhivehi_norm_f1']:.2f}}} & "
                f"\\textbf{{{m['norm_containment']:.2f}}} & {m['chrf_pp']:.2f} \\\\\n"
            )
        f.write("\\midrule\n")
        for mlabel, m in report["dual_ref_gold_99"].items():
            f.write(
                f"Dual-Ref Gold ($n=99$) & {mlabel} & {m['n_items']} & "
                f"{m['exact_surface_f1']:.2f} & \\textbf{{{m['dhivehi_norm_f1']:.2f}}} & "
                f"\\textbf{{{m['norm_containment']:.2f}}} & {m['chrf_pp']:.2f} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

    if args.run_neural:
        import torch
        import torch.nn.functional as F

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

        if args.dry_run:
            embed_fn = lambda s: F.normalize(
                torch.tensor([float((ord(c) * (i + 1)) % 97) for i, c in enumerate((s + " " * 32)[:32])], dtype=torch.float32),
                p=2,
                dim=0,
            )
        else:
            from transformers import AutoModel, AutoTokenizer
            e5_repo = cfg["wp5_multiref_and_norm_eval"]["metrics"]["neural_embedding_model"]
            e5_tok = AutoTokenizer.from_pretrained(e5_repo)
            e5_mod = AutoModel.from_pretrained(e5_repo).to(device).eval()

            def embed_fn(s: str) -> torch.Tensor:
                with torch.no_grad():
                    enc = e5_tok(f"query: {s}", return_tensors="pt", truncation=True, max_length=256).to(device)
                    out = e5_mod(**enc)
                    pooled = out.last_hidden_state.mean(dim=1).squeeze(0).float().cpu()
                    return F.normalize(pooled, p=2, dim=0)

        # Compute E5 cosine similarity across Dual-Ref QA pairs
        report["neural_e5_dual_ref"] = {}
        for model_label, fpath in qa_files:
            if not fpath.exists():
                continue
            with open(fpath, "r", encoding="utf-8") as f:
                rows = json.load(f)
            limit = args.max_samples or (4 if args.dry_run else len(rows))
            cos_scores = []
            for r in rows[:limit]:
                q_txt = r.get("question", "").strip()
                if q_txt in dual_ref_by_question:
                    r1, r2 = dual_ref_by_question[q_txt]
                    vp = embed_fn(r.get("prediction", ""))
                    v1 = embed_fn(r1)
                    v2 = embed_fn(r2)
                    cos_scores.append(float(max(torch.dot(vp, v1).item(), torch.dot(vp, v2).item()) * 100.0))
            if cos_scores:
                report["neural_e5_dual_ref"][model_label] = round(sum(cos_scores) / len(cos_scores), 2)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info("Computed neural E5 similarity: %s", report["neural_e5_dual_ref"])

    logger.info("Saved WP5 summary to %s and LaTeX table to %s", out_json, tex_path)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
WP1 - Script 02: Pre-Training Contamination Audit (Min-K% Log-Probability Test) & Track B Split Export
Addresses Reviewer 1 Criticism #5:
  1. Computes token-level log-probabilities, Perplexity, and Min-K% (K=20%) scores (Shi et al., ICLR 2024)
     comparing Stratum 1 (Public Web Constitutional/Gov sentences, n=200) vs. Stratum 2 (Unindexed Archival
     MNU Saruna Viyavi OCR sentences, n=200) across Qwen2.5-3B-Instruct and Llama-3.2-3B-Instruct.
  2. Exports Track B (100% Human-Authored & Unindexed Archival Clean Split) to data/processed/track_b_human_clean.
  3. Supports --dry-run on CPU/MPS using a tiny in-memory LlamaForCausalLM to verify all tensor operations,
     statistical tests, LaTeX table generation, and PDF figure plotting with zero GPU cost.
"""
import json
import math
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from utils import build_base_parser, get_vram_stats, load_yaml_config, set_deterministic_seed, setup_logger


def load_strata_samples(max_samples: int = 200) -> Tuple[List[str], List[str]]:
    """Load Stratum 1 (Constitutional/Gov Translation) and Stratum 2 (Unindexed Saruna OCR)."""
    stratum1: List[str] = []
    trans_p = Path("data/v1_repo/translation/translation.jsonl")
    if trans_p.exists():
        with open(trans_p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                dv = unicodedata.normalize("NFC", r.get("translation", {}).get("dv", "").strip())
                if len(dv) >= 40:
                    stratum1.append(dv)
                if len(stratum1) >= max_samples:
                    break

    stratum2: List[str] = []
    saruna_p = Path("data/saruna_ocr/saruna_viyavi_archive.jsonl")
    if saruna_p.exists():
        with open(saruna_p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                txt = unicodedata.normalize("NFC", r.get("text", "").strip())
                # Take sentence-sized slices matching Stratum 1 length distribution (60..240 chars)
                for sent in txt.split("۔"):
                    s = sent.strip()
                    if 50 <= len(s) <= 240:
                        stratum2.append(s)
                        break
                if len(stratum2) >= max_samples:
                    break

    return stratum1[:max_samples], stratum2[:max_samples]


def export_track_b_clean_split(out_dir: Path) -> Dict[str, int]:
    """Export Track B (100% Human-Authored & Unindexed Archival Clean Benchmark Subset)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"saruna_archival_qa_contexts": 0, "human_dualref_qa_gold": 0}

    saruna_src = Path("data/saruna_ocr/saruna_viyavi_archive.jsonl")
    saruna_dst = out_dir / "track_b_saruna_archival_passages.jsonl"
    if saruna_src.exists():
        with open(saruna_src, "r", encoding="utf-8") as fin, open(saruna_dst, "w", encoding="utf-8") as fout:
            for i, line in enumerate(fin):
                if i >= 500:
                    break
                fout.write(line)
                counts["saruna_archival_qa_contexts"] += 1

    dual_src = Path("data/annotation/dualref_qa_gold_99.jsonl")
    dual_dst = out_dir / "track_b_human_dualref_qa_99.jsonl"
    if dual_src.exists():
        with open(dual_src, "r", encoding="utf-8") as fin, open(dual_dst, "w", encoding="utf-8") as fout:
            for line in fin:
                fout.write(line)
                counts["human_dualref_qa_gold"] += 1

    return counts


def compute_mink_score_for_text(
    model: Any,
    input_ids: torch.Tensor,
    k_percent: float = 20.0,
) -> Tuple[float, float]:
    """
    Compute Min-K% average log-probability (Shi et al., ICLR 2024) and token perplexity
    for a single tokenized sequence of shape (1, T).
    """
    if input_ids.shape[1] < 4:
        return -10.0, 100.0
    with torch.no_grad():
        outputs = model(input_ids=input_ids)
        logits = outputs.logits[:, :-1, :].float()
        targets = input_ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).squeeze(0)

    vals = token_log_probs.detach().cpu().numpy()
    k_count = max(1, int(math.ceil(len(vals) * (k_percent / 100.0))))
    lowest_k = np.sort(vals)[:k_count]
    mink_score = float(np.mean(lowest_k))
    mean_nll = float(-np.mean(vals))
    ppl = float(math.exp(min(mean_nll, 20.0)))
    return mink_score, ppl


def build_tiny_dummy_model_and_tokenizer(device: str) -> Tuple[Any, Any]:
    """Construct a tiny in-memory LlamaForCausalLM for --dry-run CPU smoke testing."""
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=1024,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(cfg).to(device).eval()

    class ByteDummyTokenizer:
        def encode_tensor(self, text: str) -> torch.Tensor:
            b = [int(x) + 10 for x in text.encode("utf-8")[:256]]
            return torch.tensor([b], dtype=torch.long, device=device)

    return model, ByteDummyTokenizer()


def mann_whitney_p_value(x: List[float], y: List[float]) -> float:
    """Two-sided normal-approximated Mann-Whitney U p-value (no scipy dependency required)."""
    a = np.array(x, dtype=np.float64)
    b = np.array(y, dtype=np.float64)
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0
    combined = np.concatenate([a, b])
    order = np.argsort(combined)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(combined) + 1)
    r1 = np.sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    sigma = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0 + 1e-9)
    z = abs(u1 - mu) / sigma
    return float(math.erfc(z / math.sqrt(2.0)))


def main() -> None:
    parser = build_base_parser(
        description="WP1 Part B: Compute Min-K% (K=20%) token log-probabilities across Constitutional vs. Saruna strata.",
        default_config="configs/wp1_corpus_dedup.yaml",
    )
    parser.add_argument("--k-percent", type=float, default=20.0, help="Percentile K for Min-K% probability test.")
    parser.add_argument("--append-model", action="append", default=[], help="Append model as name::path::4bit(0|1) without overwriting existing JSON.")
    args = parser.parse_args()

    logger = setup_logger("02_mink_contamination_audit")
    set_deterministic_seed(args.seed)
    cfg = load_yaml_config(args.config)
    mink_cfg = cfg["mink_contamination_audit"]

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    n_samples = args.max_samples or (4 if args.dry_run else mink_cfg["sample_size_per_stratum"])
    s1_texts, s2_texts = load_strata_samples(n_samples)
    logger.info("Loaded %d Stratum 1 (Constitutional/Gov) and %d Stratum 2 (Unindexed Saruna OCR) samples on device=%s.", len(s1_texts), len(s2_texts), device)

    track_b_counts = export_track_b_clean_split(Path(cfg["stratified_benchmark_tracks"]["track_b_output_dir"]))
    logger.info("Exported Track B human/archival clean split: %s", track_b_counts)

    out_json = Path(mink_cfg["outputs"]["json_metrics"])
    if args.append_model:
        results_summary = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {"k_percent": args.k_percent, "n_per_stratum": len(s1_texts), "models": {}}
        models_to_eval = []
        for spec in args.append_model:
            parts = spec.split("::")
            models_to_eval.append({"name": parts[0], "repo_id": parts[1], "load_in_4bit": len(parts) > 2 and parts[2] == "1"})
    else:
        models_to_eval = mink_cfg["models"][:2] if not args.dry_run else [{"name": "Tiny-SmokeTest-CausalLM", "repo_id": "dummy"}]
        results_summary: Dict[str, Any] = {"k_percent": args.k_percent, "n_per_stratum": len(s1_texts), "models": {}}

    for m_info in models_to_eval:
        m_name = m_info["name"]
        repo_id = m_info["repo_id"]
        if args.dry_run or repo_id == "dummy":
            model, dummy_tok = build_tiny_dummy_model_and_tokenizer(device)
            encode_fn = dummy_tok.encode_tensor
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
            lkw: Dict[str, Any] = {"local_files_only": True, "device_map": "auto" if device == "cuda" else None}
            if "gemma-2" in repo_id.lower() or "gemma-2" in m_name.lower():
                lkw["attn_implementation"] = "eager"
            if m_info.get("load_in_4bit") and device == "cuda":
                lkw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
                )
            else:
                lkw["torch_dtype"] = torch.bfloat16 if device == "cuda" else torch.float32
            model = AutoModelForCausalLM.from_pretrained(repo_id, **lkw)
            if device != "cuda":
                model = model.to(device)
            model.eval()
            encode_fn = lambda txt: tok(txt, return_tensors="pt", truncation=True, max_length=256).input_ids.to(model.device)

        s1_mink, s1_ppl = [], []
        for t in s1_texts:
            mk, pp = compute_mink_score_for_text(model, encode_fn(t), args.k_percent)
            s1_mink.append(mk)
            s1_ppl.append(pp)

        s2_mink, s2_ppl = [], []
        for t in s2_texts:
            mk, pp = compute_mink_score_for_text(model, encode_fn(t), args.k_percent)
            s2_mink.append(mk)
            s2_ppl.append(pp)

        p_val = mann_whitney_p_value(s1_mink, s2_mink)
        results_summary["models"][m_name] = {
            "stratum1_constitutional_mink_mean": round(float(np.mean(s1_mink)), 4),
            "stratum1_constitutional_mink_std": round(float(np.std(s1_mink)), 4),
            "stratum2_saruna_ocr_mink_mean": round(float(np.mean(s2_mink)), 4),
            "stratum2_saruna_ocr_mink_std": round(float(np.std(s2_mink)), 4),
            "delta_mink": round(float(np.mean(s1_mink) - np.mean(s2_mink)), 4),
            "mann_whitney_p_value": round(p_val, 4),
            "s1_raw": s1_mink,
            "s2_raw": s2_mink,
        }
        logger.info("%s -> Stratum1 Min-K%%=%.4f | Stratum2 Min-K%%=%.4f | p=%.4f", m_name, np.mean(s1_mink), np.mean(s2_mink), p_val)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_json = Path(mink_cfg["outputs"]["json_metrics"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)

    tex_path = Path(mink_cfg["outputs"]["latex_table"])
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Auto-generated by scripts/02_mink_contamination_audit.py (WP1 Part B Min-K% Audit)\n")
        f.write("\\begin{table}[t]\n\\centering\n\\small\n")
        f.write("\\caption{Pre-Training Contamination Audit via $\\text{Min-}20\\%$ Log-Probability (Shi et al., 2024) Comparing Web-Indexed Constitutional Sentences vs. Unindexed Archival \\textit{Saruna} OCR Passages.}\n")
        f.write("\\label{tab:contamination_mink}\n")
        f.write("\\begin{tabular}{lcccc}\n\\toprule\n")
        f.write("Model & Constitutional $\\text{Min-}20\\%$ & Archival \\textit{Saruna} $\\text{Min-}20\\%$ & $\\Delta$ & $p$-value \\\\\n\\midrule\n")
        for m_name, m_res in results_summary["models"].items():
            f.write(
                f"{m_name} & ${m_res['stratum1_constitutional_mink_mean']:.3f} \\pm {m_res['stratum1_constitutional_mink_std']:.3f}$ & "
                f"${m_res['stratum2_saruna_ocr_mink_mean']:.3f} \\pm {m_res['stratum2_saruna_ocr_mink_std']:.3f}$ & "
                f"${m_res['delta_mink']:+.3f}$ & ${m_res['mann_whitney_p_value']:.3f}$ \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # Generate PDF boxplot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_path = Path(mink_cfg["outputs"]["figure_pdf"])
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        plot_data, plot_labels = [], []
        for m_name, m_res in results_summary["models"].items():
            plot_data.extend([m_res["s1_raw"], m_res["s2_raw"]])
            plot_labels.extend([f"{m_name}\n(Const.)", f"{m_name}\n(Saruna)"])
        try:
            ax.boxplot(plot_data, tick_labels=plot_labels)
        except TypeError:
            ax.boxplot(plot_data, labels=plot_labels)
        ax.set_ylabel("Min-20% Token Log-Probability")
        ax.set_title("WP1 Pre-Training Contamination Audit (Constitutional vs. Saruna OCR)")
        fig.tight_layout()
        fig.savefig(fig_path)
        plt.close(fig)
    except Exception as e:
        logger.warning("Could not render matplotlib PDF (%s)", e)

    logger.info("Saved WP1 Min-K%% metrics to %s and table to %s (VRAM=%s)", out_json, tex_path, json.dumps(get_vram_stats()))


if __name__ == "__main__":
    main()

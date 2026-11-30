# Dhivehi-Bench v2.0

**Paper:** *Dhivehi-Bench: Multi-Task Benchmarking, Mechanistic Diagnosis, and Grapheme-Bound Vocabulary Adaptation for the Maldivian Language*

**Venue:** Submitted to *ACM Transactions on Asian and Low-Resource Language Information Processing (TALLIP)*.

Dhivehi-Bench v2.0 combines multi-task evaluation for Dhivehi with mechanistic diagnosis of byte-fallback decoding, grapheme-bound tokenizer adaptation, controlled bilingual supervised fine-tuning (SFT), and human evaluation. This repository contains the release code, five trained tokenizers, configuration files, and verified aggregate results needed to inspect and reproduce the reported analyses.

## Data and code availability

The full benchmark splits—**5,220 full items**, a **1,000-item offline Dual-Reference Subset**, and a **500-item MCQ split**—are hosted on Hugging Face at [`ubaidhullah05/dhivehi-bench`](https://huggingface.co/datasets/ubaidhullah05/dhivehi-bench). They will be publicly available **upon publication** under **CC BY-NC 4.0**, with **confidential reviewer access during peer review**.

Code and trained tokenizers are released under the [MIT License](LICENSE). Raw test-set references, blind-evaluation keys, model checkpoints, predictions, logs, and the raw pretraining corpus are not included in this repository. See [`data/README.md`](data/README.md) for the dataset pointer.

## Repository structure

```text
dhivehi-bench/
├── scripts/                         # Reproduction, evaluation, audit, and figure scripts
│   ├── 01_build_dedup_corpus.py
│   ├── 04_train_thaana_grapheme_bpe.py
│   ├── ...
│   ├── 32_compute_1d_1e_1f_stats.py
│   ├── utils.py
│   └── verify_tokenizers.py         # Preserved v1 tokenizer-verification entry point
├── configs/                         # WP1–WP5 experiment and environment YAML files
├── results/
│   ├── tokenizers/                  # Five trained tokenizer artifacts
│   │   ├── thaana_grapheme_bpe_8192/
│   │   ├── thaana_grapheme_bpe_16384/
│   │   ├── sp_unigram_grapheme_8192/
│   │   ├── sp_unigram_raw_8192/
│   │   └── naive_bpe_8192/
│   └── *.json                       # Frozen, verified aggregate result summaries
├── v1_construction/                 # Archived v1 construction and lm-eval modules
│   ├── mcq/
│   ├── context_qa/
│   ├── translation/
│   └── evaluation/
├── data/README.md                   # Dataset splits and Hugging Face location
├── requirements.txt
├── LICENSE
└── README.md
```

The annotated `v1.0` tag preserves the original repository before the v2.0 reorganization.

## Pipeline walkthrough

Run commands from the repository root. Numbered scripts follow the work packages in the paper; suffixes distinguish additional controls and audits.

| Script | Paper section / role |
|---|---|
| `01_build_dedup_corpus.py` | Corpus construction, orthographic filtering, deduplication, and benchmark firewall |
| `02_mink_contamination_audit.py` | Min-K% pretraining-contamination audit and Track B split export |
| `03_mechanistic_entropy_logitlens.py` | Mechanistic four-pillar probing: entropy, periodicity, logit lens, and byte fallback |
| `04_train_thaana_grapheme_bpe.py` | `Thaana-GraphemeBPE` +8k/+16k training and intrinsic fertility comparison |
| `04b_build_clean_sft_pairs.py` | Clean, zero-leakage Stage-2 SFT pair construction |
| `05_focus_tokalign_init.py` | FOCUS/TokAlign initialization and M1–M5 embedding initialization controls |
| `06_train_stage1_stage2.py` | Controlled bilingual SFT: lexical alignment, QLoRA SFT, and evaluation for M0/M2–M5 |
| `07_automated_error_taxonomy.py` | Six-class deterministic error taxonomy and Gwet's AC1 agreement analysis |
| `08_multiref_norm_eval.py` | Dual-reference chrF++, Dhivehi-NormF1, and span-containment evaluation |
| `09_build_dhivehi_adapt_mix.py` | Decontaminated 40,000-sample Dhivehi-Adapt-Mix construction |
| `09_curation_bias_naturalness_audit.py` | Corpus curation-bias and linguistic-naturalness audit |
| `09_train_sft_comparison.py` | Controlled paired M0-SFT versus M5-SFT comparison |
| `10_test_sentencepiece_unigram.py` | `Thaana-GraphemeUnigram` and SentencePiece intrinsic controls |
| `11_prepare_human_eval_v2.py` | Stratified sampler and pack builder for expanded blind human evaluation |
| `12_human_annotation_studio.py` | Local annotation interface for human evaluation |
| `13_score_expanded_human_eval.py` | Blind win-rate, multi-reference, and inter-annotator agreement scoring |
| `14_run_extended_ablations.py` | Extended mechanistic Condition-D ablation |
| `15_deep_mechanistic_probing.py` | Deep 36-layer probing across M0, M0-SFT, M2-SFT, M5, and M5-SFT |
| `15b_statistical_rigor_audits.py` | Statistical-rigor, tokenizer round-trip, and intrinsic-ablation audits |
| `16_infinigram_finish.py` | Infini-gram contamination queries for Presidency News and offline Saruna |
| `16_split_and_import_trans_txt.py` | Offline dual-reference translation split/import utility |
| `17_cross_arch_mechanistic_q3.py` | Cross-architecture mechanistic replication |
| `17_export_standalone_blind_html.py` | Zero-leakage standalone 200-item blind-evaluation export |
| `18_generate_tallip_figures.py` | Tokenizer Pareto and dual-reference result figures |
| `18_import_qa_defects_fixed.py` | Reviewed QA gold-correction import utility |
| `19_generate_benchmark_fig.py` | Benchmark-composition figure |
| `19b_bootstrap_cluster_audits.py` | Bootstrap and clustered statistical audits |
| `20_generate_tokenization_fig.py` | Tokenization and grapheme-binding figure generation |
| `21_generate_pipeline_fig.py` | Four-stage pipeline/architecture figure generation |
| `22_robustness_cpu_audits.py` | CPU-only robustness and reviewer-response audits |
| `23_round2_zero_gpu_audits.py` | Additional contamination, truncation, and metric-robustness audits |
| `24_run_m6_naive_bpe_control.py` | Matched M6 Naive BPE + FOCUS + bilingual SFT control |
| `25_run_english_retention_probe.py` | General-domain English retention probe |
| `26_score_m6_control_and_bootstrap.py` | M6 control scoring and paired bootstrap comparison |
| `27_finish_qwen_eng_and_m6_mcq.py` | Remaining Qwen English-retention and M6 MCQ evaluation |
| `28_final_pre_sub_audits.py` | Final zero-GPU pre-submission consistency audits |
| `29_run_round3_gpu_controls.py` | Comprehensive controlled GPU evaluation for M0/M5/M6 |
| `30_run_round3_cpu_audits.py` | Final CPU-only verification audits |
| `31_run_round3_cpu_qa500_and_naive_stats.py` | N=500 QA and Naive BPE statistical controls |
| `32_compute_1d_1e_1f_stats.py` | Exact paired bootstrap statistics for M5-SFT versus M6-SFT |
| `verify_tokenizers.py` | Foundation-model tokenization tax and Thaana vocabulary-coverage verification |

Shared functionality is in `utils.py`; `build_visual_inspection_report.py` assembles qualitative examples. The shell entry points (`autodl_bootstrap.sh`, `run_all_autodl_gpu.sh`, `run_clean_wp3_all_scales.sh`, `run_extended_closing.sh`, `run_gemma2_wp3.sh`, and `run_sft_comparison.sh`) orchestrate the corresponding Python pipelines.

## Key results

All values below are the frozen manuscript results for **N=500**. Paired translation and QA values are reported as **Protocol A / Protocol B**; Val BPB contrasts `Thaana-GraphemeBPE` M5-SFT with the matched Naive BPE M6-SFT control.

| Model | Regime | Method | Translation chrF++ | Dual QA NormF1 | Val BPB |
|---|---:|---|---|---|---:|
| Gemma-2-2B-It | II | M0-SFT | **33.38** (Ref 2) | **19.15%** | — |
| Gemma-2-2B-It | II | M6-SFT, Naive BPE | **40.01 / 42.52** (A/B) | **53.60% / 53.25%** (A/B) | 1.480 |
| Gemma-2-2B-It | II | M5-SFT, `Thaana-GraphemeBPE` | **40.97 / 42.62** (A/B) | **53.92%** | **1.258** |
| Qwen2.5-3B-Instruct | I | M0-SFT | **1.35** | — | — |
| Qwen2.5-3B-Instruct | I | M6-SFT, Naive BPE | **23.52 / 29.32** (A/B) | **52.61% / 55.78%** (A/B) | 0.815 |
| Qwen2.5-3B-Instruct | I | M5-SFT, `Thaana-GraphemeBPE` | **30.77 / 36.19** (A/B) | **44.55% / 45.49%** (A/B) | **0.775** |

### Blind human evaluation

For the **200-item, two-rater blind evaluation** of M5-SFT versus M0-SFT under Protocol A:

| Comparison | M5-SFT non-tie win rate |
|---|---:|
| Overall | **89.5%** |
| Qwen2.5-3B-Instruct | **100.0%** |
| Gemma-2-2B-It | **78.1%** |

Inter-annotator agreement: **observed agreement P_o = 86.0%** and **Gwet's AC1 = 0.79**.

Machine-readable summaries backing these tables and the associated audits are in [`results/`](results/).

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Verify foundation-model tokenizers and Thaana coverage
python3 scripts/verify_tokenizers.py

# Train the +8k/+16k Thaana-GraphemeBPE tokenizers
python3 scripts/04_train_thaana_grapheme_bpe.py
```

Tokenizer training and corpus scripts expect the corresponding source data described in the paper and `data/README.md`. Model training and inference additionally require the specified Hugging Face model access and suitable GPU resources. CPU-only audit scripts can be run independently where indicated by their docstrings.

## License

- **Code and trained tokenizers:** [MIT License](LICENSE).
- **Benchmark datasets:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

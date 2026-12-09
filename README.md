# ThaanaGrapheme

Code, trained tokenizers, diagnostic probes, and evaluation scripts for addressing tokenization-induced generation collapse in Maldivian (Dhivehi, Thaana script) Large Language Models.

## What this repository contains

- **`Thaana-GraphemeBPE` (`scripts/04_train_thaana_grapheme_bpe.py`, `results/tokenizers/`):** Training-time Private Use Area (PUA) consonant–*fili* ligature binding that learns +8k and +16k subwords and decodes them bijectively back to standard NFC UTF-8 before vocabulary grafting (zero PUA codepoints at inference), alongside matched naive-BPE and SentencePiece Unigram controls.
- **Tokenizer verification (`scripts/verify_tokenizers.py`):** Reproduces Thaana Unicode coverage (`U+0780–U+07BF`) and fertility audits across open-weights foundation models.
- **Prompt templates (`prompts/`):** Task prompt templates (`dhivehi_mcq.yaml`, `dhivehi_squad.yaml`, `dhivehi_translation.yaml`) for standardized multi-task evaluation.
- **Decontamination firewall & contamination audits (`scripts/01`, `02`, `09_build_dhivehi_adapt_mix.py`, `16_infinigram_finish.py`):** Deterministic 3-tier deduplication and benchmark firewall, `Min-20%` log-probability checks, and `infini-gram` substring queries.
- **Mechanistic probing (`scripts/03`, `15`, `17`, `29`):** Layer-wise attention entropy, logit-lens byte-fragment emission, cosine anisotropy / Linear CKA / cross-lingual retrieval, and autoregressive limit-cycle diagnostics across `Qwen2.5-3B-Instruct` and `Llama-3.1-8B-Instruct`.
- **Vocabulary grafting, SFT, & evaluation (`scripts/05`, `06`, `07`, `08`, `09_train_sft_comparison.py`, `24`–`32`):** Embedding initialization (`Mean`, `WECHSEL`, `FOCUS`), bilingual QLoRA SFT (`M0-SFT`, `M2-SFT`, `M5-SFT`, `M6-SFT`, `M0-SFT-Untrunc`), `Dhivehi-NormF1` and harmonized `chrF`/`chrF++` evaluation, 6-class structural error taxonomy, and zero-shot English retention probes (`ARC-Challenge`, `HellaSwag`).
- **Aggregate results (`results/*.json`):** Machine-readable evaluation, probing, and statistical bootstrap summaries.

## Data availability

Raw benchmark items, offline dual references (`Ref 2`), blind human-evaluation keys, model checkpoints, and pre-training corpora are not stored in this repository. Benchmark splits (`5,220` full items, `1,000`-item Dual-Reference Evaluation Subset, and `500`-item MCQ split) are hosted on Hugging Face ([`ubaidhullah05/dhivehi-bench`](https://huggingface.co/datasets/ubaidhullah05/dhivehi-bench)) under CC BY-NC 4.0 (see [`data/README.md`](data/README.md)).

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Verify foundation-model Thaana tokenizer coverage
python3 scripts/verify_tokenizers.py

# Train +8k / +16k Thaana-GraphemeBPE tokenizers
python3 scripts/04_train_thaana_grapheme_bpe.py
```

## License

- **Code and trained tokenizers:** [MIT License](LICENSE).
- **Benchmark datasets (external release):** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

#!/usr/bin/env python3
"""Compute exact paired bootstrap stats (B=10,000) for Qwen2.5-3B M5-SFT vs M6-SFT (1D) and print 1D/1E/1F summaries."""
import importlib.util
import json
import os
import sys
import unicodedata
from pathlib import Path
from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


wp3 = _load("wp3", "06_train_stage1_stage2.py")
tax07 = _load("tax07", "07_automated_error_taxonomy.py")
r30 = _load("r30", "30_run_round3_cpu_audits.py")
CHRF2 = CHRF(word_order=2)


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    gpu = json.loads((ROOT / "results/round3_gpu_controls.json").read_text(encoding="utf-8"))
    mt_gold = load_jsonl(ROOT / "data/human_eval_v2/trans_dual_ref_500.jsonl")
    qa_gold = load_jsonl(ROOT / "data/human_eval_v2/qa_dual_ref_500.jsonl")

    def by_id(fn):
        return {str(r["id"]): str(r["prediction"]) for r in load_jsonl(ROOT / "results/predictions" / fn)}

    m5_mt_a = by_id("sft_qwen3b_M5_SFT_protoA_trans.jsonl")
    m5_mt_b = by_id("sft_qwen3b_M5_SFT_protoB_trans.jsonl")
    m6_mt_a = by_id("dual500_qwen3b_M6_SFT_protoA_trans.jsonl")
    m6_mt_b = by_id("dual500_qwen3b_M6_SFT_protoB_trans.jsonl")

    m5_qa_a = by_id("dual500_qwen3b_M5_SFT_protoA_qa.jsonl")
    m5_qa_b = by_id("dual500_qwen3b_M5_SFT_protoB_qa.jsonl")
    m6_qa_a = by_id("dual500_qwen3b_M6_SFT_protoA_qa.jsonl")
    m6_qa_b = by_id("dual500_qwen3b_M6_SFT_protoB_qa.jsonl")

    mt_ids = [str(r["id"]) for r in mt_gold]
    qa_ids = [str(r["id"]) for r in qa_gold]
    mt_by_id = {str(r["id"]): r for r in mt_gold}
    qa_by_id = {str(r["id"]): r for r in qa_gold}

    def mt_vecs(pm, refk):
        return [CHRF2.sentence_score(pm[i], [mt_by_id[i][refk]]).score for i in mt_ids]

    def qa_vecs(pm, which="r2"):
        out = []
        for i in qa_ids:
            r = qa_by_id[i]
            f1 = wp3.compute_dhivehi_norm_f1(pm[i], r["ref1"])
            f2 = wp3.compute_dhivehi_norm_f1(pm[i], r["ref2"])
            out.append(f2 if which == "r2" else max(f1, f2))
        return out

    def fili_vec(pm, ids):
        return [100.0 if tax07.has_orphaned_or_stacked_fili(unicodedata.normalize("NFC", pm[i])) else 0.0 for i in ids]

    q3_m5_vs_m6 = {
        "mt_protoA_ref1_sent": r30.paired_boot(mt_vecs(m5_mt_a, "ref1_dv"), mt_vecs(m6_mt_a, "ref1_dv"), 10000),
        "mt_protoA_ref2_sent": r30.paired_boot(mt_vecs(m5_mt_a, "ref2_dv"), mt_vecs(m6_mt_a, "ref2_dv"), 10000),
        "mt_protoB_ref2_sent": r30.paired_boot(mt_vecs(m5_mt_b, "ref2_dv"), mt_vecs(m6_mt_b, "ref2_dv"), 10000),
        "qa_protoA_ref2": r30.paired_boot(qa_vecs(m5_qa_a, "r2"), qa_vecs(m6_qa_a, "r2"), 10000),
        "qa_protoA_dual": r30.paired_boot(qa_vecs(m5_qa_a, "du"), qa_vecs(m6_qa_a, "du"), 10000),
        "qa_protoB_ref2": r30.paired_boot(qa_vecs(m5_qa_b, "r2"), qa_vecs(m6_qa_b, "r2"), 10000),
        "qa_protoB_dual": r30.paired_boot(qa_vecs(m5_qa_b, "du"), qa_vecs(m6_qa_b, "du"), 10000),
        "mt_protoA_fili": r30.paired_boot(fili_vec(m5_mt_a, mt_ids), fili_vec(m6_mt_a, mt_ids), 10000),
        "qa_protoA_fili": r30.paired_boot(fili_vec(m5_qa_a, qa_ids), fili_vec(m6_qa_a, qa_ids), 10000),
    }

    # Summarize 1F compactly
    p1f_summary = {}
    for mtag, vars_dict in gpu.get("subtask_1f_deconf_probe", {}).items():
        p1f_summary[mtag] = {}
        for var, v in vars_dict.items():
            p3 = v["pillar3_pooling"]
            p1f_summary[mtag][var] = {
                "len": v["mean_dv_tok_len"],
                "l8_13_H": v["pillar1_l8_13_norm_ent"],
                "late_H": v["pillar1_late_norm_ent"],
                "final_byte_pct": v["pillar2_final_byte_frag_pct"],
                "final_top1": v["pillar2_final_top1_prob"],
                "word": {k: p3["word"][k] for k in ("l0_anisotropy", "final_anisotropy", "peak_cka", "peak_cka_layer", "peak_recall1", "peak_recall1_ci95", "peak_recall5")},
                "mean": {k: p3["mean"][k] for k in ("l0_anisotropy", "final_anisotropy", "peak_cka", "peak_cka_layer", "peak_recall1", "peak_recall1_ci95", "peak_recall5")},
                "last": {k: p3["last"][k] for k in ("l0_anisotropy", "final_anisotropy", "peak_cka", "peak_cka_layer", "peak_recall1", "peak_recall1_ci95", "peak_recall5")},
                "pillar4": v["pillar4"],
            }

    out = {
        "qwen3b_m5_vs_m6_boot10k": q3_m5_vs_m6,
        "subtask_1d_qwen3b_m6": gpu.get("subtask_1d_qwen3b_m6"),
        "subtask_1e_m0_untrunc": gpu.get("subtask_1e_m0_untrunc"),
        "subtask_1f_summary": p1f_summary,
    }
    out_p = ROOT / "results/round3_1d_1e_1f_summary.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved ->", out_p)
    print(json.dumps(q3_m5_vs_m6, indent=2))


if __name__ == "__main__":
    main()

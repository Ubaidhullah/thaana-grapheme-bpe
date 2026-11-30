#!/usr/bin/env python3
"""
PART 3: Expanded Multi-Reference + IAA + Blind Win-Rate Evaluator & LaTeX Table Generator.
Works cleanly on partial or complete annotations in data/human_eval_v2/.
Outputs:
  - results/wp5_expanded_human_eval.json
  - results/tables/tab_wp5_expanded_multiref.tex
"""
import collections
import glob
import importlib.util
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sacrebleu.metrics import CHRF

CHRF_METRIC = CHRF(word_order=2)
DATA_DIR = Path("data/human_eval_v2")

_SPEC = importlib.util.spec_from_file_location("wp3_base", str(Path(__file__).parent / "06_train_stage1_stage2.py"))
assert _SPEC and _SPEC.loader
wp3 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wp3)


def surface_tokens(text: str) -> List[str]:
    t = unicodedata.normalize("NFC", text).strip()
    t = re.sub(r"[.,!?;:\"'“”‘’()\[\]؟،۔\-]+", " ", t)
    return [w for w in t.split() if w]


def exact_surface_f1(pred: str, gold: str) -> float:
    return wp3.compute_f1_pair(surface_tokens(pred), surface_tokens(gold))


def norm_containment(pred: str, gold: str) -> float:
    p = set(wp3.normalize_dhivehi_morphemes(pred))
    g = set(wp3.normalize_dhivehi_morphemes(gold))
    if not g:
        return 0.0
    return 100.0 * len(p & g) / len(g)


def agreement_stats(labels_a: List[str], labels_b: List[str]) -> Dict[str, Any]:
    n = len(labels_a)
    if n == 0:
        return {"n": 0, "accuracy": None, "cohens_kappa": None, "brennan_prediger_kappa": None, "gwets_ac1": None}
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    cats = sorted(set(labels_a) | set(labels_b))
    k = max(len(cats), 2)
    ca = collections.Counter(labels_a)
    cb = collections.Counter(labels_b)
    pe_cohen = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    cohen = (po - pe_cohen) / (1.0 - pe_cohen) if pe_cohen < 1.0 else 1.0
    bp = (po - 1.0 / k) / (1.0 - 1.0 / k)
    pi = {c: (ca[c] + cb[c]) / (2.0 * n) for c in cats}
    pe_ac1 = sum(pi[c] * (1.0 - pi[c]) for c in cats) / (k - 1)
    ac1 = (po - pe_ac1) / (1.0 - pe_ac1) if pe_ac1 < 1.0 else 1.0
    return {
        "n": n,
        "accuracy": round(100.0 * po, 2),
        "cohens_kappa": round(cohen, 4),
        "brennan_prediger_kappa": round(bp, 4),
        "gwets_ac1": round(ac1, 4),
    }


def binomial_two_sided_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p_one = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * p_one), 6)


def wilson_ci_95(wins: int, n_non_tie: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score 95% confidence interval (in %) for a binomial proportion."""
    if n_non_tie == 0:
        return (0.0, 0.0)
    p = wins / n_non_tie
    denom = 1.0 + (z * z) / n_non_tie
    center = (p + (z * z) / (2.0 * n_non_tie)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n_non_tie)) / n_non_tie)) / denom
    return (round(max(0.0, 100.0 * (center - half)), 1), round(min(100.0, 100.0 * (center + half)), 1))


def per_class_binary_agreement(labels_a: List[str], labels_b: List[str]) -> Dict[str, Any]:
    """Per-class one-vs-rest observed agreement, prevalence, Cohen's kappa, and Gwet's AC1."""
    n = len(labels_a)
    if n == 0:
        return {}
    cats = sorted(set(labels_a) | set(labels_b))
    out: Dict[str, Any] = {}
    for c in cats:
        ba = ["1" if x == c else "0" for x in labels_a]
        bb = ["1" if x == c else "0" for x in labels_b]
        stats = agreement_stats(ba, bb)
        prev = round(100.0 * (sum(1 for x in labels_a if x == c) + sum(1 for x in labels_b if x == c)) / (2.0 * n), 1)
        out[c] = {
            "prevalence_pct": prev,
            "po_pct": stats["accuracy"],
            "cohens_kappa": stats["cohens_kappa"],
            "gwets_ac1": stats["gwets_ac1"],
        }
    return out


def paired_bootstrap_sig(scores_a: List[float], scores_b: List[float], n_boot: int = 1000, seed: int = 42) -> Dict[str, Any]:
    import random
    n = min(len(scores_a), len(scores_b))
    if n == 0:
        return {"n": 0, "delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    rng = random.Random(seed)
    diffs = [scores_a[i] - scores_b[i] for i in range(n)]
    obs = sum(diffs) / n
    boot_means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    ci_low = boot_means[int(0.025 * n_boot)]
    ci_high = boot_means[min(n_boot - 1, int(0.975 * n_boot))]
    # Two-sided bootstrap p-value via centered null shift
    centered = [m - obs for m in boot_means]
    extreme = sum(1 for c in centered if abs(c) >= abs(obs))
    p_val = max(1.0 / n_boot, extreme / n_boot)
    return {
        "n": n,
        "mean_a": round(sum(scores_a[:n]) / n, 2),
        "mean_b": round(sum(scores_b[:n]) / n, 2),
        "delta": round(obs, 2),
        "ci_95": [round(ci_low, 2), round(ci_high, 2)],
        "p_value": round(p_val, 4),
    }


def eval_qa_dual_ref() -> Dict[str, Any]:
    qa_p = DATA_DIR / "qa_dual_ref_500.jsonl"
    if not qa_p.exists():
        qa_p = DATA_DIR / "qa_dual_ref_250.jsonl"
    qa_rows = [json.loads(l) for l in open(qa_p, "r", encoding="utf-8") if l.strip()]
    completed = [r for r in qa_rows if r.get("ref2", "").strip()]
    human_exact = [exact_surface_f1(r["ref2"], r["ref1"]) for r in completed]
    human_norm = [wp3.compute_dhivehi_norm_f1(r["ref2"], r["ref1"]) for r in completed]
    mean_w_r1 = round(sum(len(r["ref1"].split()) for r in completed) / max(len(completed), 1), 2)
    mean_w_r2 = round(sum(len(r["ref2"].split()) for r in completed) / max(len(completed), 1), 2)

    defect_counts: collections.Counter = collections.Counter()
    for r in qa_rows:
        for t in r.get("defect_tags", []):
            defect_counts[t] += 1

    models_out: Dict[str, Any] = {}
    clean_models_out: Dict[str, Any] = {}
    per_item_scores: Dict[str, Dict[str, Dict[str, float]]] = {}
    defect_ids = {
        str(r["id"])
        for r in completed
        if any(t in ("ocr_defect", "question_typo") for t in r.get("defect_tags", []))
    }

    def _score_qa_preds(mname: str, by_id: Dict[str, str], use_question: bool = False) -> None:
        if use_question:
            matched = [r for r in completed if (r.get("question_original") or r["question"]).strip() in by_id]
        else:
            matched = [r for r in completed if str(r["id"]) in by_id]
        if not matched:
            return
        s1_ex, s1_nm, s2_ex, s2_nm, d_ex, d_nm, d_cnt, d_chrf = [], [], [], [], [], [], [], []
        c_s1_nm, c_s2_nm, c_d_ex, c_d_nm = [], [], [], []
        item_rec: Dict[str, Dict[str, float]] = {}
        for r in matched:
            key = (r.get("question_original") or r["question"]).strip() if use_question else str(r["id"])
            pr = by_id[key]
            r1, r2 = r["ref1"], r["ref2"]
            v1_ex, v1_nm = exact_surface_f1(pr, r1), wp3.compute_dhivehi_norm_f1(pr, r1)
            v2_ex, v2_nm = exact_surface_f1(pr, r2), wp3.compute_dhivehi_norm_f1(pr, r2)
            s1_ex.append(v1_ex)
            s1_nm.append(v1_nm)
            s2_ex.append(v2_ex)
            s2_nm.append(v2_nm)
            d_ex.append(max(v1_ex, v2_ex))
            d_nm.append(max(v1_nm, v2_nm))
            d_cnt.append(max(norm_containment(pr, r1), norm_containment(pr, r2)))
            d_chrf.append(max(CHRF_METRIC.sentence_score(pr, [r1]).score, CHRF_METRIC.sentence_score(pr, [r2]).score))
            rid = str(r["id"])
            item_rec[rid] = {"ref2_nf1": v2_nm, "dual_nf1": max(v1_nm, v2_nm)}
            if rid not in defect_ids:
                c_s1_nm.append(v1_nm)
                c_s2_nm.append(v2_nm)
                c_d_ex.append(max(v1_ex, v2_ex))
                c_d_nm.append(max(v1_nm, v2_nm))
        n = len(matched)
        per_item_scores[mname] = item_rec
        models_out[mname] = {
            "n_matched": n,
            "ref1_exact_f1": round(sum(s1_ex) / n, 2),
            "ref1_norm_f1": round(sum(s1_nm) / n, 2),
            "ref2_exact_f1": round(sum(s2_ex) / n, 2),
            "ref2_norm_f1": round(sum(s2_nm) / n, 2),
            "dual_exact_f1": round(sum(d_ex) / n, 2),
            "dual_norm_f1": round(sum(d_nm) / n, 2),
            "dual_norm_containment": round(sum(d_cnt) / n, 2),
            "dual_chrf_pp": round(sum(d_chrf) / n, 2),
        }
        cn = len(c_d_nm)
        if cn:
            clean_models_out[mname] = {
                "n_matched": cn,
                "ref1_norm_f1": round(sum(c_s1_nm) / cn, 2),
                "ref2_norm_f1": round(sum(c_s2_nm) / cn, 2),
                "dual_norm_f1": round(sum(c_d_nm) / cn, 2),
                "dual_exact_f1": round(sum(c_d_ex) / cn, 2),
            }

    for p_str in sorted(glob.glob("results/predictions/*qa*.jsonl")):
        p = Path(p_str)
        preds = {str(r["id"]): r["prediction"] for r in (json.loads(l) for l in open(p, "r", encoding="utf-8") if l.strip())}
        _score_qa_preds(p.stem, preds, use_question=False)

    frontier_qa = {
        "Gemma-4-31B-It": Path("data/v1_repo/results/squad_gemma4_full.json"),
        "Gemini-3.8-Pro": Path("data/v1_repo/results/squad_gemini38.json"),
        "Llama-3.1-70B-Instruct": Path("data/v1_repo/results/squad_llama70b.json"),
        "Qwen-2.5-72B-Instruct": Path("data/v1_repo/results/squad_qwen72b.json"),
        "Gemma-2-27B-It": Path("data/v1_repo/results/squad_gemma27b.json"),
    }
    for fname, fp in frontier_qa.items():
        if fp.exists():
            f_rows = json.load(open(fp, "r", encoding="utf-8"))
            by_q = {str(r.get("question", "")).strip(): str(r.get("prediction", "")) for r in f_rows if r.get("question")}
            _score_qa_preds(fname, by_q, use_question=True)

    return {
        "total_pack": len(qa_rows),
        "completed_dual_ref": len(completed),
        "mean_words_ref1": mean_w_r1,
        "mean_words_ref2": mean_w_r2,
        "defect_tag_counts": dict(defect_counts),
        "human_ceiling": {
            "exact_surface_f1": round(sum(human_exact) / max(len(human_exact), 1), 2),
            "dhivehi_norm_f1": round(sum(human_norm) / max(len(human_norm), 1), 2),
        },
        "models": models_out,
        "defect_free_sensitivity": {
            "n_excluded_defect_items": len(defect_ids),
            "models": clean_models_out,
        },
        "_per_item": per_item_scores,
    }


def eval_trans_dual_ref(include_needs_review: bool = True) -> Dict[str, Any]:
    tr_p = DATA_DIR / "trans_dual_ref_500.jsonl"
    if not tr_p.exists():
        tr_p = DATA_DIR / "trans_dual_ref_100.jsonl"
    tr_rows = [json.loads(l) for l in open(tr_p, "r", encoding="utf-8") if l.strip()]
    completed = [r for r in tr_rows if r.get("ref2_dv", "").strip()]
    human_chrf = [CHRF_METRIC.sentence_score(r["ref2_dv"], [r["ref1_dv"]]).score for r in completed]
    human_corpus_chrf = round(CHRF_METRIC.corpus_score([r["ref2_dv"] for r in completed], [[r["ref1_dv"] for r in completed]]).score, 2) if completed else None
    mean_w_r1 = round(sum(len(r["ref1_dv"].split()) for r in completed) / max(len(completed), 1), 2)
    mean_w_r2 = round(sum(len(r["ref2_dv"].split()) for r in completed) / max(len(completed), 1), 2)

    defect_counts: collections.Counter = collections.Counter()
    for r in tr_rows:
        for t in r.get("defect_tags", []):
            defect_counts[t] += 1

    models_out: Dict[str, Any] = {}
    per_item_scores: Dict[str, Dict[str, Dict[str, float]]] = {}
    tagged_chrf_deltas: Dict[str, List[float]] = collections.defaultdict(list)

    def _score_model_preds(mname: str, by_id_or_en: Dict[str, str], use_en: bool = False) -> None:
        target_rows = completed if completed else tr_rows
        if use_en:
            matched = [r for r in target_rows if r["source_en"].strip() in by_id_or_en]
            hyps = [by_id_or_en[r["source_en"].strip()] for r in matched]
        else:
            matched = [r for r in target_rows if str(r["id"]) in by_id_or_en]
            hyps = [by_id_or_en[str(r["id"])] for r in matched]
        if not matched:
            return
        r1s = [r["ref1_dv"] for r in matched]
        single_chrf = round(CHRF_METRIC.corpus_score(hyps, [r1s]).score, 2)
        entry: Dict[str, Any] = {"n_matched": len(matched), "ref1_chrf_pp": single_chrf}
        item_rec: Dict[str, Dict[str, float]] = {}
        if completed:
            r2s = [r["ref2_dv"] for r in matched]
            ref2_chrf = round(CHRF_METRIC.corpus_score(hyps, [r2s]).score, 2)
            multi_chrf = round(CHRF_METRIC.corpus_score(hyps, [r1s, r2s]).score, 2)
            pair_max = []
            for r, h, a, b in zip(matched, hyps, r1s, r2s):
                s1 = CHRF_METRIC.sentence_score(h, [a]).score
                s2 = CHRF_METRIC.sentence_score(h, [b]).score
                pair_max.append(max(s1, s2))
                item_rec[str(r["id"])] = {"ref2_chrf": s2, "dual_max_chrf": max(s1, s2)}
                for t in r.get("defect_tags", []):
                    tagged_chrf_deltas[t].append(s2 - s1)
            entry["ref2_chrf_pp"] = ref2_chrf
            entry["dual_sacrebleu_chrf_pp"] = multi_chrf
            entry["dual_pairwise_max_chrf_pp"] = round(sum(pair_max) / len(pair_max), 2)
        per_item_scores[mname] = item_rec
        models_out[mname] = entry

    for p_str in sorted(glob.glob("results/predictions/*trans*.jsonl")):
        p = Path(p_str)
        preds = {str(r["id"]): r["prediction"] for r in (json.loads(l) for l in open(p, "r", encoding="utf-8") if l.strip())}
        _score_model_preds(p.stem, preds, use_en=False)

    frontier_map = {
        "Gemma-4-31B-It": Path("data/v1_repo/results/translation_gemma4_full.json"),
        "Gemini-3.8-Pro": Path("data/v1_repo/results/translation_gemini38.json"),
        "Llama-3.1-70B-Instruct": Path("data/v1_repo/results/translation_llama70b.json"),
        "Qwen-2.5-72B-Instruct": Path("data/v1_repo/results/translation_qwen72b.json"),
        "Gemma-2-27B-It": Path("data/v1_repo/results/translation_gemma27b.json"),
    }
    for fname, fp in frontier_map.items():
        if fp.exists():
            f_rows = json.load(open(fp, "r", encoding="utf-8"))
            by_en = {str(r.get("english", "")).strip(): str(r.get("prediction", "")) for r in f_rows if r.get("english")}
            _score_model_preds(fname, by_en, use_en=True)

    defect_delta_summary = {
        k: {"count": defect_counts.get(k, 0), "mean_ref2_minus_ref1_chrf": round(sum(v) / len(v), 2)}
        for k, v in tagged_chrf_deltas.items()
    }

    return {
        "total_pack": len(tr_rows),
        "completed_dual_ref": len(completed),
        "mean_words_ref1": mean_w_r1,
        "mean_words_ref2": mean_w_r2,
        "defect_tag_counts": dict(defect_counts),
        "defect_ref2_minus_ref1_deltas": defect_delta_summary,
        "human_self_chrf_pp": round(sum(human_chrf) / len(human_chrf), 2) if human_chrf else None,
        "human_self_corpus_chrf_pp": human_corpus_chrf,
        "models": models_out,
        "_per_item": per_item_scores,
    }


def _summarize_pref_counts(counts: Dict[str, int]) -> Dict[str, Any]:
    w, t, l = counts["win_m5"], counts["tie"], counts["loss_m5"]
    tot = w + t + l
    non_tie = w + l
    non_tie_rate = round(100.0 * w / max(non_tie, 1), 1) if non_tie else None
    w_lo, w_hi = wilson_ci_95(w, non_tie)
    return {
        "win_m5": w,
        "tie": t,
        "loss_m5": l,
        "total": tot,
        "win_pct": round(100.0 * w / max(tot, 1), 1),
        "tie_pct": round(100.0 * t / max(tot, 1), 1),
        "loss_pct": round(100.0 * l / max(tot, 1), 1),
        "non_tie_n": non_tie,
        "non_tie_win_pct": non_tie_rate,
        "wilson_95_ci": [w_lo, w_hi],
        "binomial_p": binomial_two_sided_p(w, l),
    }


def _slice_key(k: dict) -> str:
    fam_raw = str(k.get("family", "")).lower()
    fam = "Gemma-2-2B" if "gemma" in fam_raw else ("Qwen2.5-3B" if "qwen" in fam_raw else fam_raw or "Unknown")
    task_raw = str(k.get("task", "")).lower()
    task = "QA" if "qa" in task_raw else ("MT" if ("en_dv" in task_raw or "trans" in task_raw or "mt" in task_raw) else task_raw or "Unknown")
    return f"{fam} {task}"


def eval_blind_and_iaa() -> Dict[str, Any]:
    key_p = DATA_DIR / "blind_eval_key.json"
    if not key_p.exists():
        return {"raters": {}, "pooled_preferences": {}, "iaa_2rater": None}
    key_map = json.loads(key_p.read_text(encoding="utf-8"))
    rater_files = sorted(glob.glob(str(DATA_DIR / "blind_ratings_*.jsonl")))
    raters_out: Dict[str, Any] = {}
    rater_maps: Dict[str, Dict[str, dict]] = {}
    pooled_slice_counts: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"win_m5": 0, "tie": 0, "loss_m5": 0})
    pooled_all_counts: Dict[str, int] = {"win_m5": 0, "tie": 0, "loss_m5": 0}

    for rf in rater_files:
        rname = Path(rf).stem.replace("blind_ratings_", "")
        rows = [json.loads(l) for l in open(rf, "r", encoding="utf-8") if l.strip()]
        norm_map: Dict[str, dict] = {}
        for r in rows:
            bid = str(r.get("blind_id") or r.get("id") or "")
            p_raw = str(r.get("pref") or r.get("preference") or "").strip()
            p_norm = "tie" if p_raw.lower() == "tie" else p_raw.upper()
            norm_map[bid] = {**r, "blind_id": bid, "pref": p_norm}
        rater_maps[rname] = norm_map

        groups: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"win_m5": 0, "tie": 0, "loss_m5": 0})
        slice_groups: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"win_m5": 0, "tie": 0, "loss_m5": 0})
        overall_counts: Dict[str, int] = {"win_m5": 0, "tie": 0, "loss_m5": 0}
        hum_tags, auto_tags = [], []
        for r in norm_map.values():
            k = key_map.get(r["blind_id"])
            if not k:
                continue
            grp = "SFT (M5-SFT vs M0-SFT)" if "SFT" in k["model_a"] or "SFT" in k["model_b"] else "Mono (M5 vs M0)"
            skey = _slice_key(k)
            pref = r.get("pref")
            outcome = None
            if pref == "tie":
                outcome = "tie"
            elif pref in ("A", "B"):
                winner_model = k["model_a"] if pref == "A" else k["model_b"]
                outcome = "win_m5" if "M5" in winner_model else "loss_m5"
            if outcome:
                groups[grp][outcome] += 1
                slice_groups[skey][outcome] += 1
                overall_counts[outcome] += 1
                pooled_slice_counts[skey][outcome] += 1
                pooled_all_counts[outcome] += 1
            hum_tags.extend([r.get("tag_a", ""), r.get("tag_b", "")])
            auto_tags.extend([k["auto_class_a"], k["auto_class_b"]])

        unblinded = {gname: _summarize_pref_counts(counts) for gname, counts in groups.items()}
        by_family_task = {skey: _summarize_pref_counts(counts) for skey, counts in sorted(slice_groups.items())}
        by_family_task["Pooled (All)"] = _summarize_pref_counts(overall_counts)

        raters_out[rname] = {
            "n_rated": len(rows),
            "unblinded_preferences": unblinded,
            "by_family_task": by_family_task,
            "human_vs_auto_taxonomy": agreement_stats(hum_tags, auto_tags),
            "human_vs_auto_per_class": per_class_binary_agreement(hum_tags, auto_tags),
        }

    pooled_preferences: Dict[str, Any] = {}
    if pooled_all_counts["win_m5"] + pooled_all_counts["tie"] + pooled_all_counts["loss_m5"] > 0:
        for skey, counts in sorted(pooled_slice_counts.items()):
            pooled_preferences[skey] = _summarize_pref_counts(counts)
        pooled_preferences["Pooled (All)"] = _summarize_pref_counts(pooled_all_counts)

    iaa_2rater = None
    rnames = sorted(rater_maps.keys())
    if len(rnames) >= 2:
        m1, m2 = rater_maps[rnames[0]], rater_maps[rnames[1]]
        common = sorted(set(m1.keys()) & set(m2.keys()))
        if common:
            t1, t2, p1, p2 = [], [], [], []
            for bid in common:
                t1.extend([m1[bid]["tag_a"], m1[bid]["tag_b"]])
                t2.extend([m2[bid]["tag_a"], m2[bid]["tag_b"]])
                p1.append(m1[bid]["pref"])
                p2.append(m2[bid]["pref"])
            iaa_2rater = {
                "raters": [rnames[0], rnames[1]],
                "common_items": len(common),
                "taxonomy_iaa": agreement_stats(t1, t2),
                "taxonomy_iaa_per_class": per_class_binary_agreement(t1, t2),
                "preference_iaa": agreement_stats(p1, p2),
            }

    return {"raters": raters_out, "pooled_preferences": pooled_preferences, "iaa_2rater": iaa_2rater}


def write_latex_table(res: Dict[str, Any]) -> None:
    qa = res["qa_dual_ref"]
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Model / Human Ceiling} & \textbf{Ref1 Ex} & \textbf{Ref2 Ex} & \textbf{Dual Ex} & \textbf{Ref1 NF1} & \textbf{Ref2 NF1} & \textbf{Dual NF1} \\",
        r"\midrule",
        rf"Human Expert Ref 2 vs. Ref 1 ($n={qa['completed_dual_ref']}$) & {qa['human_ceiling']['exact_surface_f1']:.2f} & -- & -- & {qa['human_ceiling']['dhivehi_norm_f1']:.2f} & -- & -- \\",
        r"\midrule",
    ]
    for mname, m in qa["models"].items():
        clean_name = mname.replace("_", r"\_")
        tex.append(
            rf"{clean_name} & {m['ref1_exact_f1']:.2f} & {m['ref2_exact_f1']:.2f} & {m['dual_exact_f1']:.2f} & {m['ref1_norm_f1']:.2f} & {m['ref2_norm_f1']:.2f} & {m['dual_norm_f1']:.2f} \\"
        )
    tex += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Expanded dual-reference QA evaluation ($n={qa['completed_dual_ref']}/{qa['total_pack']}$ completed items) isolating Ref 1 (archival) vs. Ref 2 (offline unmemorizable) vs. Dual-Ref.}}",
        r"\label{tab:wp5_expanded_multiref}",
        r"\end{table}",
    ]
    out_tex = Path("results/tables/tab_wp5_expanded_multiref.tex")
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(tex) + "\n", encoding="utf-8")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-needs-review", action="store_true", help="Score preview including needs_review items into wp5_expanded_human_eval_preview.json.")
    args = parser.parse_args()

    qa_full = eval_qa_dual_ref()
    tr_full = eval_trans_dual_ref(include_needs_review=True)
    qa_items_map = qa_full.pop("_per_item", {})
    tr_items_map = tr_full.pop("_per_item", {})

    def _boot_pair(imap: dict, a: str, b: str, metric: str) -> Dict[str, Any]:
        ma, mb = imap.get(a, {}), imap.get(b, {})
        common = sorted(set(ma.keys()) & set(mb.keys()))
        return paired_bootstrap_sig([ma[i][metric] for i in common], [mb[i][metric] for i in common], n_boot=1000, seed=42)

    bootstrap = {
        "qa_norm_f1": {
            "gemma2b_M5_vs_M0_protoA_ref2": _boot_pair(qa_items_map, "sft_gemma2b_M5_SFT_protoA_qa", "sft_gemma2b_M0_SFT_protoA_qa", "ref2_nf1"),
            "gemma2b_M5_vs_M0_protoA_dual": _boot_pair(qa_items_map, "sft_gemma2b_M5_SFT_protoA_qa", "sft_gemma2b_M0_SFT_protoA_qa", "dual_nf1"),
            "gemma2b_M5_vs_M0_protoB_ref2": _boot_pair(qa_items_map, "sft_gemma2b_M5_SFT_protoB_qa", "sft_gemma2b_M0_SFT_protoB_qa", "ref2_nf1"),
            "gemma2b_M5_vs_M0_protoB_dual": _boot_pair(qa_items_map, "sft_gemma2b_M5_SFT_protoB_qa", "sft_gemma2b_M0_SFT_protoB_qa", "dual_nf1"),
            "qwen3b_M5_vs_M0_protoA_ref2": _boot_pair(qa_items_map, "sft_qwen3b_M5_SFT_protoA_qa", "sft_qwen3b_M0_SFT_protoA_qa", "ref2_nf1"),
            "qwen3b_M5_vs_M0_protoA_dual": _boot_pair(qa_items_map, "sft_qwen3b_M5_SFT_protoA_qa", "sft_qwen3b_M0_SFT_protoA_qa", "dual_nf1"),
            "qwen3b_M5_vs_M2_protoA_ref2": _boot_pair(qa_items_map, "sft_qwen3b_M5_SFT_protoA_qa", "sft_qwen3b_M2_SFT_protoA_qa", "ref2_nf1"),
            "qwen3b_M5_vs_M2_protoA_dual": _boot_pair(qa_items_map, "sft_qwen3b_M5_SFT_protoA_qa", "sft_qwen3b_M2_SFT_protoA_qa", "dual_nf1"),
        },
        "trans_chrf_pp": {
            "gemma2b_M5_vs_M0_protoA_ref2": _boot_pair(tr_items_map, "sft_gemma2b_M5_SFT_protoA_trans", "sft_gemma2b_M0_SFT_protoA_trans", "ref2_chrf"),
            "gemma2b_M5_vs_M0_protoA_dual": _boot_pair(tr_items_map, "sft_gemma2b_M5_SFT_protoA_trans", "sft_gemma2b_M0_SFT_protoA_trans", "dual_max_chrf"),
            "gemma2b_M5_vs_M0_protoB_ref2": _boot_pair(tr_items_map, "sft_gemma2b_M5_SFT_protoB_trans", "sft_gemma2b_M0_SFT_protoB_trans", "ref2_chrf"),
            "gemma2b_M5_vs_M0_protoB_dual": _boot_pair(tr_items_map, "sft_gemma2b_M5_SFT_protoB_trans", "sft_gemma2b_M0_SFT_protoB_trans", "dual_max_chrf"),
            "qwen3b_M5_vs_M0_protoA_ref2": _boot_pair(tr_items_map, "sft_qwen3b_M5_SFT_protoA_trans", "sft_qwen3b_M0_SFT_protoA_trans", "ref2_chrf"),
            "qwen3b_M5_vs_M0_protoA_dual": _boot_pair(tr_items_map, "sft_qwen3b_M5_SFT_protoA_trans", "sft_qwen3b_M0_SFT_protoA_trans", "dual_max_chrf"),
            "qwen3b_M5_vs_M2_protoA_ref2": _boot_pair(tr_items_map, "sft_qwen3b_M5_SFT_protoA_trans", "sft_qwen3b_M2_SFT_protoA_trans", "ref2_chrf"),
            "qwen3b_M5_vs_M2_protoA_dual": _boot_pair(tr_items_map, "sft_qwen3b_M5_SFT_protoA_trans", "sft_qwen3b_M2_SFT_protoA_trans", "dual_max_chrf"),
            "gemma2b_M5_protoB_vs_Gemini38Pro_ref2": _boot_pair(tr_items_map, "sft_gemma2b_M5_SFT_protoB_trans", "Gemini-3.8-Pro", "ref2_chrf"),
            "gemma2b_M5_protoB_vs_Gemma4_31B_ref2": _boot_pair(tr_items_map, "sft_gemma2b_M5_SFT_protoB_trans", "Gemma-4-31B-It", "ref2_chrf"),
        },
    }

    res = {
        "qa_dual_ref": qa_full,
        "trans_dual_ref": tr_full,
        "paired_bootstrap_1000": bootstrap,
        "blind_and_iaa": eval_blind_and_iaa(),
    }
    if args.include_needs_review:
        out_json = Path("results/wp5_expanded_human_eval_preview.json")
        out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        out_json = Path("results/wp5_expanded_human_eval.json")
        out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        write_latex_table(res)

    qa = res["qa_dual_ref"]
    tr = res["trans_dual_ref"]
    print(f"QA Gold-500: {qa['completed_dual_ref']}/{qa['total_pack']} | MeanWords(Ref1/Ref2)={qa['mean_words_ref1']}/{qa['mean_words_ref2']} | Human Ceiling Exact={qa['human_ceiling']['exact_surface_f1']}% vs NormF1={qa['human_ceiling']['dhivehi_norm_f1']}% | Defect tags: {qa['defect_tag_counts']}")
    qa_keys = [
        ("Gemma-2-2B M0-SFT (ProtoA)", "sft_gemma2b_M0_SFT_protoA_qa"),
        ("Gemma-2-2B M5-SFT (ProtoA)", "sft_gemma2b_M5_SFT_protoA_qa"),
        ("Gemma-2-2B M5-SFT (ProtoB)", "sft_gemma2b_M5_SFT_protoB_qa"),
        ("Qwen2.5-3B M0-SFT (ProtoA)", "sft_qwen3b_M0_SFT_protoA_qa"),
        ("Qwen2.5-3B M2-SFT (ProtoA)", "sft_qwen3b_M2_SFT_protoA_qa"),
        ("Qwen2.5-3B M5-SFT (ProtoA)", "sft_qwen3b_M5_SFT_protoA_qa"),
        ("Qwen2.5-3B M5-SFT (ProtoB)", "sft_qwen3b_M5_SFT_protoB_qa"),
        ("Gemma-3-270M-ctx (ProtoA)", "sft_gemma3_270m_eval_only_protoA_qa"),
        ("Gemma-4-31B-It", "Gemma-4-31B-It"),
        ("Gemini-3.8-Pro", "Gemini-3.8-Pro"),
        ("Llama-3.1-70B-Instruct", "Llama-3.1-70B-Instruct"),
        ("Qwen-2.5-72B-Instruct", "Qwen-2.5-72B-Instruct"),
        ("Gemma-2-27B-It", "Gemma-2-27B-It"),
    ]
    print(f"{'QA Model':<30} | {'N':>4} | {'Ref1 NF1':>8} | {'Ref2 NF1':>8} | {'Dual NF1':>8} | {'Dual Ex':>7}")
    print("-" * 76)
    for lbl, k in qa_keys:
        if k in qa["models"]:
            m = qa["models"][k]
            print(f"{lbl:<30} | {m['n_matched']:>4} | {m['ref1_norm_f1']:>8.2f} | {m['ref2_norm_f1']:>8.2f} | {m['dual_norm_f1']:>8.2f} | {m['dual_exact_f1']:>7.2f}")

    sens = qa.get("defect_free_sensitivity", {})
    clean_m = sens.get("models", {})
    if clean_m:
        print(f"\n=== QA Defect-Free Sensitivity Check (Excluded {sens.get('n_excluded_defect_items', 0)} repaired defect items) ===")
        print(f"{'QA Model':<30} | {'N_full':>6} | {'Dual_full':>9} | {'N_clean':>7} | {'Dual_clean':>10} | {'Diff':>6} | {'Ref2_clean':>10}")
        print("-" * 92)
        for lbl, k in qa_keys:
            if k in qa["models"] and k in clean_m:
                mf = qa["models"][k]
                mc = clean_m[k]
                diff = mc["dual_norm_f1"] - mf["dual_norm_f1"]
                print(f"{lbl:<30} | {mf['n_matched']:>6} | {mf['dual_norm_f1']:>9.2f} | {mc['n_matched']:>7} | {mc['dual_norm_f1']:>10.2f} | {diff:>+6.2f} | {mc['ref2_norm_f1']:>10.2f}")

    print(f"\nTrans Gold-500: {tr['completed_dual_ref']}/{tr['total_pack']} | MeanWords(Ref1/Ref2)={tr['mean_words_ref1']}/{tr['mean_words_ref2']} | Human Self-chrF++ (sent/corpus)={tr['human_self_chrf_pp']} / {tr['human_self_corpus_chrf_pp']} | Defect tags: {tr['defect_tag_counts']}")
    disp_keys = [
        ("Gemma-2-2B M0-SFT (ProtoA)", "sft_gemma2b_M0_SFT_protoA_trans"),
        ("Gemma-2-2B M0-SFT (ProtoB)", "sft_gemma2b_M0_SFT_protoB_trans"),
        ("Gemma-2-2B M5-SFT (ProtoA)", "sft_gemma2b_M5_SFT_protoA_trans"),
        ("Gemma-2-2B M5-SFT (ProtoB)", "sft_gemma2b_M5_SFT_protoB_trans"),
        ("Qwen2.5-3B M0-SFT (ProtoA)", "sft_qwen3b_M0_SFT_protoA_trans"),
        ("Qwen2.5-3B M2-SFT (ProtoA)", "sft_qwen3b_M2_SFT_protoA_trans"),
        ("Qwen2.5-3B M5-SFT (ProtoA)", "sft_qwen3b_M5_SFT_protoA_trans"),
        ("Qwen2.5-3B M5-SFT (ProtoB)", "sft_qwen3b_M5_SFT_protoB_trans"),
        ("Gemma-3-270M-ctx (ProtoA)", "sft_gemma3_270m_eval_only_protoA_trans"),
        ("Gemma-4-31B-It", "Gemma-4-31B-It"),
        ("Gemini-3.8-Pro", "Gemini-3.8-Pro"),
        ("Llama-3.1-70B-Instruct", "Llama-3.1-70B-Instruct"),
        ("Qwen-2.5-72B-Instruct", "Qwen-2.5-72B-Instruct"),
        ("Gemma-2-27B-It", "Gemma-2-27B-It"),
    ]
    print(f"{'Trans Model':<30} | {'N':>4} | {'Ref1':>6} | {'Ref2':>6} | {'Dual(SB)':>8} | {'Dual(Max)':>9}")
    print("-" * 76)
    for lbl, k in disp_keys:
        if k in tr["models"]:
            m = tr["models"][k]
            print(f"{lbl:<30} | {m['n_matched']:>4} | {m.get('ref1_chrf_pp', 0):>6.2f} | {m.get('ref2_chrf_pp', 0):>6.2f} | {m.get('dual_sacrebleu_chrf_pp', 0):>8.2f} | {m.get('dual_pairwise_max_chrf_pp', 0):>9.2f}")

    print("\n=== Paired Bootstrap Significance (B=1000, seed=42) ===")
    for grp, tests in bootstrap.items():
        print(f"[{grp}]")
        for tname, s in tests.items():
            print(f"  {tname:<40s}: delta={s['delta']:+6.2f} 95%CI={s['ci_95']} p={s['p_value']}")

    blind = res["blind_and_iaa"]
    print("\n=== Blind 200-Item A/B Preference & Two-Rater Taxonomy (Table 21 Ingestion) ===")
    for rname, rdata in blind.get("raters", {}).items():
        print(f"[Rater: {rname} (n={rdata['n_rated']})]")
        for skey, s in rdata.get("by_family_task", {}).items():
            print(f"  {skey:<18s} | W/T/L={s['win_m5']}/{s['tie']}/{s['loss_m5']} ({s['win_pct']:.1f}/{s['tie_pct']:.1f}/{s['loss_pct']:.1f}%) | Non-Tie Win={s['non_tie_win_pct']}% Wilson95={s['wilson_95_ci']} | p={s['binomial_p']}")
    if blind.get("pooled_preferences"):
        print("[Pooled Across Raters]")
        for skey, s in blind["pooled_preferences"].items():
            print(f"  {skey:<18s} | W/T/L={s['win_m5']}/{s['tie']}/{s['loss_m5']} ({s['win_pct']:.1f}/{s['tie_pct']:.1f}/{s['loss_pct']:.1f}%) | Non-Tie Win={s['non_tie_win_pct']}% Wilson95={s['wilson_95_ci']} | p={s['binomial_p']}")
    iaa = blind.get("iaa_2rater")
    if iaa:
        t_iaa = iaa["taxonomy_iaa"]
        p_iaa = iaa["preference_iaa"]
        print(f"[2-Rater IAA ({iaa['raters'][0]} vs {iaa['raters'][1]}, common={iaa['common_items']})]")
        print(f"  Preference IAA: Po={p_iaa['accuracy']}% | kappa={p_iaa['cohens_kappa']} | AC1={p_iaa['gwets_ac1']}")
        print(f"  Taxonomy Pooled: Po={t_iaa['accuracy']}% | kappa={t_iaa['cohens_kappa']} | AC1={t_iaa['gwets_ac1']}")
        for cls, cs in iaa.get("taxonomy_iaa_per_class", {}).items():
            print(f"    -> {cls:<42s} | Prev={cs['prevalence_pct']:>5.1f}% | Po={cs['po_pct']:>5.1f}% | kappa={cs['cohens_kappa']:>7.4f} | AC1={cs['gwets_ac1']:>7.4f}")
    else:
        print("[2-Rater IAA]: Awaiting second rater file (blind_ratings_rater_2.jsonl).")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()

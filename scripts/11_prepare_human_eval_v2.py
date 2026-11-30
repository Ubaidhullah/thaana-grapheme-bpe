#!/usr/bin/env python3
"""
PART 1: Stratified Dataset Sampler & Pack Builder for Expanded Human Evaluation v2.
Builds:
  - data/human_eval_v2/qa_dual_ref_250.jsonl (99 completed_v1 + 151 pending)
  - data/human_eval_v2/trans_dual_ref_100.jsonl (100 EN->DV stratified by length)
  - data/human_eval_v2/blind_eval_100.jsonl (100 blind A/B + 6-class taxonomy items)
  - data/human_eval_v2/blind_eval_key.json (unblinding key + automated 6-class tags)
Supports --refresh-sft to swap in 50 M0-SFT vs M5-SFT pairs once SFT predictions land.
"""
import argparse
import collections
import json
import random
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def classify_6class(text: str, loop_flag: bool = False) -> str:
    """Automated 6-class (+ Valid) error taxonomy classifier for Dhivehi outputs."""
    t = text.strip()
    if not t:
        return "Type VI: Semantic Drift / Hallucination"
    if "\ufffd" in t:
        return "Type III: UTF-8 Byte Corruption (U+FFFD)"
    for idx, ch in enumerate(t):
        cp = ord(ch)
        if 0x07A6 <= cp <= 0x07B0:
            prev_cp = ord(t[idx - 1]) if idx > 0 else 0
            if not ((0x0780 <= prev_cp <= 0x07A5) or prev_cp == 0x07B1):
                return "Type II: Orphaned / Stacked Fili"
    has_bleed = any(
        (0x0600 <= ord(c) <= 0x06FF) or (0x0900 <= ord(c) <= 0x0DFF) or (0x4E00 <= ord(c) <= 0x9FFF) or (0x0400 <= ord(c) <= 0x04FF)
        for c in t
    )
    if has_bleed:
        return "Type V: Cross-Script Leakage (Indic/CJK/Latin)"
    if loop_flag:
        return "Type I: Oscillation / Repetition Loop"
    # Check Latin dominance (> 45% ASCII letters on expected Dhivehi output)
    alpha_chars = [c for c in t if c.isalpha()]
    if alpha_chars:
        ascii_alpha = sum(1 for c in alpha_chars if c.isascii())
        if ascii_alpha / len(alpha_chars) > 0.45:
            return "Type V: Cross-Script Leakage (Indic/CJK/Latin)"
    return "Valid / Adequate Generation"


def make_suggested_ref2(ref1: str, context: str) -> str:
    r = ref1.strip()
    for suf in ("އެވެ.", "އެވެ", "އަކީ.", "އަކީ"):
        if r.endswith(suf) and len(r) > len(suf) + 2:
            return r[: -len(suf)].strip(" ،.")
    # Bare span -> add copula variant
    base = r.rstrip(".، ")
    return f"{base}އެވެ." if base else r


def qa_question_type(q: str) -> str:
    for kw in ("ކޮބައި", "ކާކު", "ކޮން", "ކިހިނެއް"):
        if kw in q:
            return kw
    return "other"


def qa_len_bucket(ctx: str) -> str:
    w = len(ctx.split())
    if w < 120:
        return "short"
    if w <= 220:
        return "medium"
    return "long"


def trans_len_bucket(en: str) -> str:
    w = len(en.split())
    if w < 12:
        return "short"
    if w <= 25:
        return "medium"
    return "long"


def stratified_sample(items: List[Any], key_fn, target_n: int, seed: int = 42) -> List[Any]:
    rng = random.Random(seed)
    buckets: Dict[str, List[Any]] = collections.defaultdict(list)
    for it in items:
        buckets[key_fn(it)].append(it)
    for b in buckets.values():
        rng.shuffle(b)
    selected: List[Any] = []
    keys = sorted(buckets.keys())
    while len(selected) < target_n and any(buckets.values()):
        for k in keys:
            if buckets[k] and len(selected) < target_n:
                selected.append(buckets[k].pop())
    return selected


def load_pred_map(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    out: Dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[str(r["id"])] = r
    return out


def build_qa_pack(out_dir: Path) -> None:
    squad_rows = [json.loads(l) for l in open("data/v1_repo/context_qa/data/dhivehi_squad.jsonl", "r", encoding="utf-8") if l.strip()]
    q_to_squad = {r["question"].strip(): r for r in squad_rows}

    v1_rows = [json.loads(l) for l in open("data/annotation/dualref_qa_gold_99.jsonl", "r", encoding="utf-8") if l.strip()]
    pack: List[Dict[str, Any]] = []
    seen_q: set = set()
    now_iso = datetime.now(timezone.utc).isoformat()

    for idx, r in enumerate(v1_rows):
        q = r["question"].strip()
        seen_q.add(q)
        sq = q_to_squad.get(q, {})
        pack.append({
            "id": str(sq.get("id", f"v1_qa_{idx}")),
            "context": sq.get("context", ""),
            "question": q,
            "ref1": r["ref1_benchmark_gold"].strip(),
            "ref2": r["ref2_human_expert"].strip(),
            "suggested_ref2": "",
            "status": "completed_v1",
            "annotator": "hussein_aarif",
            "updated_at": now_iso,
        })

    # Remaining QA items (prefer N=500 eval slice first, then full pool)
    remaining_slice = [r for r in squad_rows[:500] if r["question"].strip() not in seen_q]
    if len(remaining_slice) < 151:
        remaining_slice = [r for r in squad_rows if r["question"].strip() not in seen_q]

    sampled = stratified_sample(
        remaining_slice,
        key_fn=lambda r: f"{qa_len_bucket(r.get('context', ''))}_{qa_question_type(r.get('question', ''))}",
        target_n=151,
        seed=42,
    )
    for r in sampled:
        ans = r.get("answer", "")
        if isinstance(ans, dict):
            ans = (ans.get("text") or [""])[0]
        ref1 = str(ans).strip()
        ctx = str(r.get("context", "")).strip()
        pack.append({
            "id": str(r["id"]),
            "context": ctx,
            "question": str(r["question"]).strip(),
            "ref1": ref1,
            "ref2": "",
            "suggested_ref2": make_suggested_ref2(ref1, ctx),
            "status": "pending",
            "annotator": "",
            "updated_at": "",
        })

    out_p = out_dir / "qa_dual_ref_250.jsonl"
    with open(out_p, "w", encoding="utf-8") as f:
        for row in pack:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Task A: wrote {len(pack)} QA items ({len(v1_rows)} completed_v1 + {len(sampled)} pending) -> {out_p}")


def build_trans_pack(out_dir: Path) -> None:
    trans_rows = [json.loads(l) for l in open("data/v1_repo/translation/translation.jsonl", "r", encoding="utf-8") if l.strip()]
    slice_500 = []
    for idx, r in enumerate(trans_rows[:500]):
        tr = r.get("translation", {})
        slice_500.append({"id": str(idx), "orig_id": r.get("id", str(idx)), "en": tr["en"].strip(), "dv": tr["dv"].strip()})

    sampled = stratified_sample(slice_500, key_fn=lambda r: trans_len_bucket(r["en"]), target_n=100, seed=42)
    out_p = out_dir / "trans_dual_ref_100.jsonl"
    with open(out_p, "w", encoding="utf-8") as f:
        for r in sampled:
            f.write(json.dumps({
                "id": r["id"],
                "source_en": r["en"],
                "ref1_dv": r["dv"],
                "ref2_dv": "",
                "length_bucket": trans_len_bucket(r["en"]),
                "status": "pending",
                "annotator": "",
                "updated_at": "",
            }, ensure_ascii=False) + "\n")
    print(f"Task B: wrote {len(sampled)} EN->DV translation items -> {out_p}")


def build_blind_pack(out_dir: Path, refresh_sft: bool = False) -> None:
    pred_dir = Path("results/predictions")
    rng = random.Random(42)

    # First 50 items: Monolingual M0 vs M5 across Qwen2.5-3B and Gemma-2-2B/9B (25 QA + 25 EN->DV)
    mono_pairs_specs = [
        ("qwen3b", "M0", "M5", pred_dir / "qwen3b_M0_stage1", pred_dir / "qwen3b_M5_stage2", 13, 13),
        ("gemma2b", "M0", "M5", pred_dir / "gemma2b_M0_stage1", pred_dir / "gemma2b_M5_stage2", 12, 12),
    ]

    # Second 50 items: SFT (M0-SFT vs M5-SFT) if present, else fallback to Qwen7B / Gemma9B M0 vs M5
    sft_ready = (pred_dir / "sft_qwen3b_M0_SFT_protoA_trans.jsonl").exists() and (pred_dir / "sft_qwen3b_M5_SFT_protoA_trans.jsonl").exists()
    if sft_ready or refresh_sft:
        second_specs = []
        if (pred_dir / "sft_qwen3b_M0_SFT_protoA_trans.jsonl").exists():
            second_specs.append(("qwen3b_sft", "M0-SFT", "M5-SFT", pred_dir / "sft_qwen3b_M0_SFT_protoA", pred_dir / "sft_qwen3b_M5_SFT_protoA", 13, 13))
        if (pred_dir / "sft_gemma2b_M0_SFT_protoA_trans.jsonl").exists():
            second_specs.append(("gemma2b_sft", "M0-SFT", "M5-SFT", pred_dir / "sft_gemma2b_M0_SFT_protoA", pred_dir / "sft_gemma2b_M5_SFT_protoA", 12, 12))
        if len(second_specs) == 1:
            second_specs[0] = ("qwen3b_sft", "M0-SFT", "M5-SFT", pred_dir / "sft_qwen3b_M0_SFT_protoA", pred_dir / "sft_qwen3b_M5_SFT_protoA", 25, 25)
    else:
        second_specs = [
            ("qwen7b", "M0", "M5", pred_dir / "qwen7b_M0_stage1", pred_dir / "qwen7b_M5_stage2", 13, 13),
            ("gemma9b", "M0", "M5", pred_dir / "gemma9b_M0_stage1", pred_dir / "gemma9b_M5_stage2", 12, 12),
        ]

    all_specs = mono_pairs_specs + second_specs
    blind_items: List[Dict[str, Any]] = []
    key_map: Dict[str, Dict[str, Any]] = {}
    item_idx = 0

    for family, m_left, m_right, p_left, p_right, n_t, n_q in all_specs:
        lt = load_pred_map(Path(f"{p_left}_trans.jsonl"))
        rt = load_pred_map(Path(f"{p_right}_trans.jsonl"))
        common_t = sorted(set(lt.keys()) & set(rt.keys()))
        rng.shuffle(common_t)
        for tid in common_t[:n_t]:
            rL, rR = lt[tid], rt[tid]
            swap = random.Random(42 + item_idx).random() < 0.5
            out_a, out_b = (rR, rL) if swap else (rL, rR)
            lbl_a, lbl_b = (m_right, m_left) if swap else (m_left, m_right)
            bid = f"blind_{item_idx:03d}"
            blind_items.append({
                "blind_id": bid,
                "task": "en_dv",
                "source": rL["en"],
                "gold_ref": rL["target"],
                "output_a": out_a["prediction"],
                "output_b": out_b["prediction"],
            })
            key_map[bid] = {
                "item_id": tid,
                "family": family,
                "task": "en_dv",
                "model_a": lbl_a,
                "model_b": lbl_b,
                "auto_class_a": classify_6class(out_a["prediction"], out_a.get("loop", False)),
                "auto_class_b": classify_6class(out_b["prediction"], out_b.get("loop", False)),
            }
            item_idx += 1

        lq = load_pred_map(Path(f"{p_left}_qa.jsonl"))
        rq = load_pred_map(Path(f"{p_right}_qa.jsonl"))
        common_q = sorted(set(lq.keys()) & set(rq.keys()))
        rng.shuffle(common_q)
        for qid in common_q[:n_q]:
            rL, rR = lq[qid], rq[qid]
            swap = random.Random(42 + item_idx).random() < 0.5
            out_a, out_b = (rR, rL) if swap else (rL, rR)
            lbl_a, lbl_b = (m_right, m_left) if swap else (m_left, m_right)
            bid = f"blind_{item_idx:03d}"
            blind_items.append({
                "blind_id": bid,
                "task": "qa",
                "source": rL["question"],
                "gold_ref": rL["target"],
                "output_a": out_a["prediction"],
                "output_b": out_b["prediction"],
            })
            key_map[bid] = {
                "item_id": qid,
                "family": family,
                "task": "qa",
                "model_a": lbl_a,
                "model_b": lbl_b,
                "auto_class_a": classify_6class(out_a["prediction"], out_a.get("loop", False)),
                "auto_class_b": classify_6class(out_b["prediction"], out_b.get("loop", False)),
            }
            item_idx += 1

    with open(out_dir / "blind_eval_100.jsonl", "w", encoding="utf-8") as f:
        for r in blind_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "blind_eval_key.json").write_text(json.dumps(key_map, indent=2, ensure_ascii=False), encoding="utf-8")
    mode_str = "SFT-refreshed" if (sft_ready or refresh_sft) else "Monolingual fallback (run --refresh-sft once SFT finishes)"
    print(f"Task C: wrote {len(blind_items)} blind A/B items [{mode_str}] -> {out_dir / 'blind_eval_100.jsonl'}")


def expand_to_500(out_dir: Path) -> None:
    """
    Preserve 100% of completed annotations from qa_dual_ref_250.jsonl and trans_dual_ref_100.jsonl
    and expand both packs to cover all 500 items from the N=500 GPU evaluation slice (no LLM prefill).
    """
    # 1. Expand QA -> qa_dual_ref_500.jsonl
    existing_qa = [json.loads(l) for l in open(out_dir / "qa_dual_ref_250.jsonl", "r", encoding="utf-8") if l.strip()]
    qa_pack: List[Dict[str, Any]] = []
    seen_qa_ids: set = set()
    seen_qa_qs: set = set()
    for r in existing_qa:
        r["suggested_ref2"] = ""
        r.setdefault("ref1_original", r["ref1"])
        r.setdefault("context_edited", "")
        r.setdefault("question_edited", "")
        r.setdefault("defect_tags", [])
        qa_pack.append(r)
        seen_qa_ids.add(str(r["id"]))
        seen_qa_qs.add(r["question"].strip())

    squad_rows = [json.loads(l) for l in open("data/v1_repo/context_qa/data/dhivehi_squad.jsonl", "r", encoding="utf-8") if l.strip()]
    for r in squad_rows[:500] + squad_rows[500:]:
        if len(qa_pack) >= 500:
            break
        rid = str(r["id"])
        q = str(r["question"]).strip()
        if rid in seen_qa_ids or q in seen_qa_qs:
            continue
        ans = r.get("answer", "")
        if isinstance(ans, dict):
            ans = (ans.get("text") or [""])[0]
        ref1 = str(ans).strip()
        qa_pack.append({
            "id": rid,
            "context": str(r.get("context", "")).strip(),
            "question": q,
            "ref1": ref1,
            "ref1_original": ref1,
            "ref2": "",
            "suggested_ref2": "",
            "context_edited": "",
            "question_edited": "",
            "defect_tags": [],
            "status": "pending",
            "annotator": "",
            "updated_at": "",
        })
        seen_qa_ids.add(rid)
        seen_qa_qs.add(q)

    qa500_p = out_dir / "qa_dual_ref_500.jsonl"
    with open(qa500_p, "w", encoding="utf-8") as f:
        for row in qa_pack:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    qa_done = sum(1 for r in qa_pack if r.get("ref2", "").strip())
    print(f"Expanded QA -> {qa500_p}: {len(qa_pack)} total ({qa_done} completed intact)")

    # 2. Expand Translation -> trans_dual_ref_500.jsonl
    existing_tr = [json.loads(l) for l in open(out_dir / "trans_dual_ref_100.jsonl", "r", encoding="utf-8") if l.strip()]
    tr_pack: List[Dict[str, Any]] = []
    seen_tr_ids: set = set()
    for r in existing_tr:
        r.setdefault("ref1_dv_original", r["ref1_dv"])
        r.setdefault("ref1_dv_cleaned", "")
        r.setdefault("defect_tags", [])
        tr_pack.append(r)
        seen_tr_ids.add(str(r["id"]))

    trans_rows = [json.loads(l) for l in open("data/v1_repo/translation/translation.jsonl", "r", encoding="utf-8") if l.strip()]
    for idx, r in enumerate(trans_rows[:500]):
        sid = str(idx)
        if sid in seen_tr_ids:
            continue
        tr = r.get("translation", {})
        en = tr["en"].strip()
        dv = tr["dv"].strip()
        tr_pack.append({
            "id": sid,
            "source_en": en,
            "ref1_dv": dv,
            "ref1_dv_original": dv,
            "ref1_dv_cleaned": "",
            "ref2_dv": "",
            "length_bucket": trans_len_bucket(en),
            "defect_tags": [],
            "status": "pending",
            "annotator": "",
            "updated_at": "",
        })
        seen_tr_ids.add(sid)

    tr500_p = out_dir / "trans_dual_ref_500.jsonl"
    with open(tr500_p, "w", encoding="utf-8") as f:
        for row in tr_pack:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tr_done = sum(1 for r in tr_pack if r.get("ref2_dv", "").strip())
    print(f"Expanded Trans -> {tr500_p}: {len(tr_pack)} total ({tr_done} completed intact)")


def expand_blind_to_200(out_dir: Path) -> None:
    """
    Back up blind_eval_100.jsonl, blind_eval_key.json, and blind_ratings_*.jsonl,
    keep all 100 existing items untouched, and append 100 new non-overlapping SFT pairs (seed=123).
    """
    import shutil
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    bdir = out_dir / "backups" / f"blind_200_{ts}"
    bdir.mkdir(parents=True, exist_ok=True)
    for fn in ["blind_eval_100.jsonl", "blind_eval_key.json"] + [p.name for p in out_dir.glob("blind_ratings_*.jsonl")]:
        src = out_dir / fn
        if src.exists():
            shutil.copy2(src, bdir / fn)

    existing_items = [json.loads(l) for l in open(out_dir / "blind_eval_100.jsonl", "r", encoding="utf-8") if l.strip()]
    key_map: Dict[str, Dict[str, Any]] = json.loads((out_dir / "blind_eval_key.json").read_text(encoding="utf-8"))

    used_trans_ids = {str(v["item_id"]) for v in key_map.values() if v.get("task") == "en_dv"}
    used_qa_ids = {str(v["item_id"]) for v in key_map.values() if v.get("task") == "qa"}

    pred_dir = Path("results/predictions")
    rng = random.Random(123)
    specs = [
        ("qwen3b_sft_v2", "M0-SFT", "M5-SFT", pred_dir / "sft_qwen3b_M0_SFT_protoA", pred_dir / "sft_qwen3b_M5_SFT_protoA", 25, 25),
        ("gemma2b_sft_v2", "M0-SFT", "M5-SFT", pred_dir / "sft_gemma2b_M0_SFT_protoA", pred_dir / "sft_gemma2b_M5_SFT_protoA", 25, 25),
    ]

    item_idx = len(existing_items)
    new_items: List[Dict[str, Any]] = []
    for family, m_left, m_right, p_left, p_right, n_t, n_q in specs:
        lt = load_pred_map(Path(f"{p_left}_trans.jsonl"))
        rt = load_pred_map(Path(f"{p_right}_trans.jsonl"))
        avail_t = sorted((set(lt.keys()) & set(rt.keys())) - used_trans_ids)
        rng.shuffle(avail_t)
        for tid in avail_t[:n_t]:
            used_trans_ids.add(tid)
            rL, rR = lt[tid], rt[tid]
            swap = random.Random(123 + item_idx).random() < 0.5
            out_a, out_b = (rR, rL) if swap else (rL, rR)
            lbl_a, lbl_b = (m_right, m_left) if swap else (m_left, m_right)
            bid = f"blind_{item_idx:03d}"
            new_items.append({
                "blind_id": bid,
                "task": "en_dv",
                "source": rL["en"],
                "gold_ref": rL["target"],
                "output_a": out_a["prediction"],
                "output_b": out_b["prediction"],
            })
            key_map[bid] = {
                "item_id": tid,
                "family": family,
                "task": "en_dv",
                "model_a": lbl_a,
                "model_b": lbl_b,
                "auto_class_a": classify_6class(out_a["prediction"], out_a.get("loop", False)),
                "auto_class_b": classify_6class(out_b["prediction"], out_b.get("loop", False)),
            }
            item_idx += 1

        lq = load_pred_map(Path(f"{p_left}_qa.jsonl"))
        rq = load_pred_map(Path(f"{p_right}_qa.jsonl"))
        avail_q = sorted((set(lq.keys()) & set(rq.keys())) - used_qa_ids)
        rng.shuffle(avail_q)
        for qid in avail_q[:n_q]:
            used_qa_ids.add(qid)
            rL, rR = lq[qid], rq[qid]
            swap = random.Random(123 + item_idx).random() < 0.5
            out_a, out_b = (rR, rL) if swap else (rL, rR)
            lbl_a, lbl_b = (m_right, m_left) if swap else (m_left, m_right)
            bid = f"blind_{item_idx:03d}"
            new_items.append({
                "blind_id": bid,
                "task": "qa",
                "source": rL["question"],
                "gold_ref": rL["target"],
                "output_a": out_a["prediction"],
                "output_b": out_b["prediction"],
            })
            key_map[bid] = {
                "item_id": qid,
                "family": family,
                "task": "qa",
                "model_a": lbl_a,
                "model_b": lbl_b,
                "auto_class_a": classify_6class(out_a["prediction"], out_a.get("loop", False)),
                "auto_class_b": classify_6class(out_b["prediction"], out_b.get("loop", False)),
            }
            item_idx += 1

    all_items = existing_items + new_items
    out_p = out_dir / "blind_eval_200.jsonl"
    with open(out_p, "w", encoding="utf-8") as f:
        for r in all_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "blind_eval_key.json").write_text(json.dumps(key_map, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Backup saved -> {bdir}")
    print(f"Expanded Blind Pack -> {out_p}: {len(all_items)} total ({len(existing_items)} existing + {len(new_items)} new)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-sft", action="store_true", help="Swap in 50 M0-SFT vs M5-SFT pairs once SFT predictions exist.")
    parser.add_argument("--expand-500", action="store_true", help="Backup & expand QA and Translation packs to 500 items.")
    parser.add_argument("--expand-blind-200", action="store_true", help="Backup & expand Blind A/B pack from 100 to 200 items.")
    args = parser.parse_args()

    out_dir = Path("data/human_eval_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.expand_blind_200:
        expand_blind_to_200(out_dir)
        return
    if args.expand_500:
        expand_to_500(out_dir)
        return
    if not args.refresh_sft:
        build_qa_pack(out_dir)
        build_trans_pack(out_dir)
    build_blind_pack(out_dir, refresh_sft=args.refresh_sft)


if __name__ == "__main__":
    main()

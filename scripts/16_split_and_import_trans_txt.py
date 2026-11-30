#!/usr/bin/env python3
"""
Split pending EN->DV translation items from data/human_eval_v2/trans_dual_ref_500.jsonl
into 3 plain UTF-8 .txt files for human collaborators, and safely re-import
completed .txt files back into trans_dual_ref_500.jsonl.
"""
import argparse
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

TRANS_JSONL = Path("data/human_eval_v2/trans_dual_ref_500.jsonl")
BATCH_DIR = Path("data/human_eval_v2/batches")
BACKUP_DIR = Path("data/human_eval_v2/backups")
ITEM_HDR_RE = re.compile(r"^===\s*ITEM\s+\d+\s*/\s*\d+\s*\|\s*ID:\s*([^\s|]+)")


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_write_jsonl(p: Path, rows: List[Dict[str, Any]]) -> None:
    tmp = p.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, p)


def export_batches(n_batches: int = 3) -> None:
    rows = read_jsonl(TRANS_JSONL)
    pending = [r for r in rows if not r.get("ref2_dv", "").strip()]
    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    # Split evenly into n_batches contiguous slices
    total = len(pending)
    base, rem = divmod(total, n_batches)
    batches: List[List[Dict[str, Any]]] = []
    idx = 0
    for b in range(n_batches):
        sz = base + (1 if b < rem else 0)
        batches.append(pending[idx : idx + sz])
        idx += sz

    for b_idx, b_rows in enumerate(batches, 1):
        out_p = BATCH_DIR / f"trans_batch_{b_idx}.txt"
        n_it = len(b_rows)
        lines: List[str] = [
            f"# DHIVEHI TRANSLATION TASK (Batch {b_idx} — {n_it} items)",
            "# Instructions:",
            "# 1. Read [EN] and [REF1_DV], then write a DIFFERENT, natural, accurate Dhivehi translation on the [YOUR_REF2_DV] line.",
            "# 2. Do NOT copy-paste [REF1_DV] unchanged—rephrase word order or wording, and fix any details missing from or extra to [EN].",
            '# 3. Do NOT edit or delete the "=== ITEM", "[EN]", or "[REF1_DV]" lines.',
            "# 4. Save as UTF-8 and send this file back when finished.",
            "========================================================================",
            "",
        ]
        for i, r in enumerate(b_rows, 1):
            en_1line = " ".join(str(r["source_en"]).split())
            r1_1line = " ".join(str(r["ref1_dv"]).split())
            lines += [
                f"=== ITEM {i} / {n_it} | ID: {r['id']} | LEN: {r.get('length_bucket', 'unknown')} ===",
                f"[EN] {en_1line}",
                f"[REF1_DV] {r1_1line}",
                "[YOUR_REF2_DV] ",
                "",
            ]
        out_p.write_text("\n".join(lines), encoding="utf-8")
        print(f"Exported Batch {b_idx}: {n_it} items -> {out_p}")

    print(f"Total pending exported: {total} (preserved {len(rows) - total} completed items untouched).")


def parse_batch_txt(path: Path) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    cur_id = None
    capturing = False
    buf: List[str] = []

    def flush() -> None:
        if cur_id is not None and buf:
            txt = " ".join(" ".join(buf).split()).strip()
            if txt:
                parsed[cur_id] = txt

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip("\r\n")
        m = ITEM_HDR_RE.match(line.strip())
        if m:
            flush()
            cur_id = m.group(1).strip()
            capturing = False
            buf = []
            continue
        if line.startswith("[EN]") or line.startswith("[REF1_DV]"):
            capturing = False
            continue
        if line.startswith("[YOUR_REF2_DV]"):
            capturing = True
            buf = [line[len("[YOUR_REF2_DV]") :].strip()]
            continue
        if capturing:
            buf.append(line.strip())

    flush()
    return parsed


def import_batches(files: List[Path], overwrite: bool = False) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    bdir = BACKUP_DIR / f"pre_import_{ts}"
    bdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TRANS_JSONL, bdir / TRANS_JSONL.name)

    rows = read_jsonl(TRANS_JSONL)
    by_id = {str(r["id"]): r for r in rows}
    now_iso = datetime.now(timezone.utc).isoformat()

    imported, skipped_ident, skipped_done = 0, 0, 0
    for fpath in files:
        if not fpath.exists():
            print(f"Skipping missing file: {fpath}")
            continue
        parsed = parse_batch_txt(fpath)
        for sid, ref2_txt in parsed.items():
            r = by_id.get(sid)
            if r is None:
                continue
            if r.get("ref2_dv", "").strip() and not overwrite:
                skipped_done += 1
                continue
            if ref2_txt == r["ref1_dv"].strip():
                skipped_ident += 1
                print(f"  [WARN] ID {sid} in {fpath.name} is identical to REF1_DV — skipped.")
                continue
            r["ref2_dv"] = ref2_txt
            r["status"] = "needs_review"
            r["annotator"] = fpath.stem
            r["updated_at"] = now_iso
            imported += 1

    atomic_write_jsonl(TRANS_JSONL, rows)
    total_done = sum(1 for r in rows if r.get("ref2_dv", "").strip())
    print(f"Backup saved -> {bdir / TRANS_JSONL.name}")
    print(f"Imported: {imported} | Skipped identical: {skipped_ident} | Skipped already done: {skipped_done}")
    print(f"Total completed in {TRANS_JSONL}: {total_done} / {len(rows)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true", help="Export pending items into 3 UTF-8 .txt batch files.")
    parser.add_argument("--import", dest="do_import", action="store_true", help="Import completed .txt batch files.")
    parser.add_argument("--files", nargs="*", default=[], help="Specific .txt files to import (defaults to batches/trans_batch_*.txt).")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing ref2_dv values.")
    args = parser.parse_args()

    if args.export:
        export_batches(3)
    elif args.do_import:
        targets = [Path(f) for f in args.files] if args.files else sorted(BATCH_DIR.glob("trans_batch_*.txt"))
        import_batches(targets, overwrite=args.overwrite)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

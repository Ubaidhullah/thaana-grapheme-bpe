#!/usr/bin/env python3
"""Import fixed QA context/question edits from qa_gold_500_defect_review_fixed.txt into qa_dual_ref_500.jsonl."""
import argparse
import datetime
import json
import re
import shutil
from pathlib import Path

DATA_DIR = Path("data/human_eval_v2")
QA_JSONL = DATA_DIR / "qa_dual_ref_500.jsonl"
DEFAULT_FIXED = DATA_DIR / "qa_gold_500_defect_review_fixed.txt"
BACKUP_DIR = DATA_DIR / "backups"


def parse_fixed_txt(path: Path) -> dict[str, dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    items: dict[str, dict[str, str]] = {}
    cur_id: str | None = None
    cur_field: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r")
        m = re.match(r"^===\s*ITEM\s+\d+\s*/\s*\d+\s*\|\s*ID:\s*([^\s=]+)\s*===$", line.strip())
        if m:
            cur_id = m.group(1).strip()
            items[cur_id] = {"fixed_context": "", "fixed_question": ""}
            cur_field = None
            continue

        if cur_id is None:
            continue

        if line.startswith("[FIXED_CONTEXT]"):
            cur_field = "fixed_context"
            val = line[len("[FIXED_CONTEXT]"):].strip()
            items[cur_id]["fixed_context"] = val
        elif line.startswith("[FIXED_QUESTION]"):
            cur_field = "fixed_question"
            val = line[len("[FIXED_QUESTION]"):].strip()
            items[cur_id]["fixed_question"] = val
        elif re.match(r"^\[(DEFECT_TAGS|CONTEXT|QUESTION|REF1|REF2)\]", line):
            cur_field = None
        elif cur_field is not None and line.strip():
            existing = items[cur_id][cur_field]
            items[cur_id][cur_field] = (existing + " " + line.strip()).strip() if existing else line.strip()

    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_FIXED)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Fixed file not found at {args.input}. "
            "Please copy qa_gold_500_defect_review_fixed.txt into data/human_eval_v2/ first."
        )

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"qa_dual_ref_500_pre_defect_fix_{ts}.jsonl"
    shutil.copy2(QA_JSONL, backup_path)
    print(f"Backed up {QA_JSONL} -> {backup_path}")

    parsed = parse_fixed_txt(args.input)
    print(f"Parsed {len(parsed)} items from {args.input}")

    rows = [json.loads(l) for l in QA_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    updated_ctx = 0
    updated_q = 0
    matched_ids = 0

    for r in rows:
        rid = str(r["id"])
        if rid not in parsed:
            continue
        matched_ids += 1
        fix = parsed[rid]

        if "context_original" not in r:
            r["context_original"] = r.get("context", "")
        if "question_original" not in r:
            r["question_original"] = r.get("question", "")

        fc = fix["fixed_context"].strip()
        fq = fix["fixed_question"].strip()

        if fc:
            r["context_edited"] = fc
            r["context"] = fc
            updated_ctx += 1
        if fq:
            r["question_edited"] = fq
            r["question"] = fq
            updated_q += 1
        if fc or fq:
            r["defect_repaired"] = True

    QA_JSONL.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    print(
        f"Updated {QA_JSONL}: matched={matched_ids}/{len(parsed)}, "
        f"context_updated={updated_ctx}, question_updated={updated_q}"
    )


if __name__ == "__main__":
    main()

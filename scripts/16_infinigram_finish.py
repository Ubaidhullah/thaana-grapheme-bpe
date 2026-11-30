#!/usr/bin/env python3
"""
Finish remaining 61 infini-gram queries (11 Presidency News + 50 Offline Saruna)
against https://api.infini-gram.io/ (v4_dolma-v1_7_llama) using polite 2.5s pacing
and exponential backoff (5s, 10s, 20s; max 3 retries), then merge into
results/stanford_review_cpu_audits.json.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

ROOT = Path(__file__).resolve().parent.parent
AUDIT_JSON = ROOT / "results/stanford_review_cpu_audits.json"
ENDPOINT = "https://api.infini-gram.io/"
INDEX = "v4_dolma-v1_7_llama"


def query_with_backoff(session: requests.Session, query: str) -> Tuple[Optional[int], Optional[str]]:
    delays = [5.0, 10.0, 20.0]
    last_err: Optional[str] = None
    for attempt in range(4):  # initial + up to 3 retries
        try:
            resp = session.post(
                ENDPOINT,
                json={"index": INDEX, "query_type": "count", "query": query},
                timeout=12,
            )
            if resp.status_code == 200:
                data = resp.json()
                if "count" in data:
                    return int(data["count"]), None
                last_err = f"Missing count key: {str(data)[:160]}"
            elif resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:160]}"
            else:
                return None, f"HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as e:
            last_err = str(e)
        if attempt < len(delays):
            time.sleep(delays[attempt])
    return None, last_err


def main() -> None:
    audits = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    q5 = audits.get("Q5_infinigram_exposure", {})
    strata_existing = q5.get("strata", {})

    # Reconstruct exact same stratified pools (seed=42) as scripts/15b_statistical_rigor_audits.py
    rng = random.Random(42)
    tr_rows = [json.loads(l) for l in open(ROOT / "data/v1_repo/translation/translation.jsonl", "r", encoding="utf-8") if l.strip()]

    const_pool = [r["translation"]["dv"].strip() for r in tr_rows if r.get("source") == "maldives_constitution" and len(r["translation"]["dv"].split()) >= 6]
    news_pool = [r["translation"]["dv"].strip() for r in tr_rows if r.get("source") in ("presidency", "presidential-address") and len(r["translation"]["dv"].split()) >= 6]

    saruna_pool: List[str] = []
    with open(ROOT / "data/processed/dhivehi_clean_pretrain.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            src = str(r.get("source", ""))
            if src in ("viyavi_ultra", "mnu_saruna_txt", "archival_ocr", "refined_manifest") or src.startswith("saruna_ocr_unused"):
                txt = r.get("text", "").strip()
                if len(txt.split()) >= 10:
                    saruna_pool.append(txt)

    rng.shuffle(const_pool)
    rng.shuffle(news_pool)
    rng.shuffle(saruna_pool)

    # Already completed: 50/50 Constitution, 39/50 Presidency News (0 hits)
    news_prev_ok = int(strata_existing.get("presidency_news_50", {}).get("n_ok", 39))
    news_remaining = news_pool[news_prev_ok:50]
    saruna_remaining = saruna_pool[:50]

    print(f"Resuming infini-gram ({INDEX}): {len(news_remaining)} Presidency News + {len(saruna_remaining)} Offline Saruna queries...")
    session = requests.Session()

    def run_batch(label: str, texts: List[str], prev_ok: int, prev_hits: int, prev_max: int) -> Dict[str, Any]:
        ok = prev_ok
        hits = prev_hits
        max_c = prev_max
        sum_c = 0
        errs = 0
        err_samples: List[str] = []
        for idx, txt in enumerate(texts, 1):
            words = txt.split()
            q = " ".join(words[: min(6, len(words))])
            c, err = query_with_backoff(session, q)
            if c is not None:
                ok += 1
                sum_c += c
                if c > 0:
                    hits += 1
                if c > max_c:
                    max_c = c
            else:
                errs += 1
                if len(err_samples) < 5 and err:
                    err_samples.append(err)
            if idx % 10 == 0 or idx == len(texts):
                print(f"  [{label}] {idx}/{len(texts)} done (ok={ok}/50, hits={hits}, errs={errs})", flush=True)
            time.sleep(2.5)
        return {
            "n_queried": 50,
            "n_ok": ok,
            "n_hits_gt0": hits,
            "hit_rate_pct": round(100.0 * hits / max(ok, 1), 2),
            "max_count": max_c,
            "mean_count": round(sum_c / max(ok, 1), 2),
            "errors_in_resume": errs,
            "sample_errors": err_samples,
        }

    news_prev = strata_existing.get("presidency_news_50", {})
    news_res = run_batch(
        "presidency_news_50",
        news_remaining,
        prev_ok=int(news_prev.get("n_ok", 39)),
        prev_hits=int(news_prev.get("n_hits_gt0", 0)),
        prev_max=int(news_prev.get("max_count", 0)),
    )
    saruna_res = run_batch(
        "offline_saruna_50",
        saruna_remaining,
        prev_ok=0,
        prev_hits=0,
        prev_max=0,
    )

    q5["strata"]["presidency_news_50"] = news_res
    q5["strata"]["offline_saruna_50"] = saruna_res
    q5["errors_total"] = news_res["errors_in_resume"] + saruna_res["errors_in_resume"]
    q5["total_ok"] = sum(s["n_ok"] for s in q5["strata"].values())
    q5["total_queried"] = sum(s["n_queried"] for s in q5["strata"].values())
    q5["total_hits_gt0"] = sum(s["n_hits_gt0"] for s in q5["strata"].values())
    audits["Q5_infinigram_exposure"] = q5
    AUDIT_JSON.write_text(json.dumps(audits, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== FINAL INFINI-GRAM EXPOSURE SUMMARY (v4_dolma-v1_7_llama) ===")
    print(f"{'Stratum':<24} | {'OK / Queried':>12} | {'Hits > 0':>8} | {'Hit Rate':>9} | {'Max Count':>9}")
    print("-" * 74)
    for k, s in q5["strata"].items():
        print(f"{k:<24} | {s['n_ok']:>4} / {s['n_queried']:<5} | {s['n_hits_gt0']:>8} | {s['hit_rate_pct']:>8.2f}% | {s['max_count']:>9}")
    print("-" * 74)
    print(f"{'TOTAL':<24} | {q5['total_ok']:>4} / {q5['total_queried']:<5} | {q5['total_hits_gt0']:>8} | {round(100.0 * q5['total_hits_gt0'] / max(q5['total_ok'], 1), 2):>8.2f}% |")
    print(f"Merged into {AUDIT_JSON}")


if __name__ == "__main__":
    main()

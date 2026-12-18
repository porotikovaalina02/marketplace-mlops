import argparse
import json
from collections import Counter
from math import ceil, isfinite
from pathlib import Path
from statistics import mean

DEFAULT_LOG = Path(__file__).resolve().parents[1] / "logs/predictions.jsonl"

def read_events(path):
    events, skipped = [], 0
    for suffix in (".3", ".2", ".1", ""):
        file = path.with_name(path.name + suffix)
        if not file.is_file():
            continue
        with file.open(encoding="utf-8-sig") as source:
            for line in source:
                try:
                    row = json.loads(line)
                    code = row["status_code"]
                    delay = row["latency_ms"]
                    if not (isinstance(code, int) and 100 <= code <= 599 and
                            isfinite(delay) and delay >= 0):
                        raise ValueError
                    if code == 200 and not (isinstance(row["requires_review"], bool)
                            and isinstance(row["category"], str)
                            and 0 <= row["confidence"] <= 1):
                        raise ValueError
                    events.append(row)
                except (KeyError, ValueError, TypeError):
                    skipped += 1
    return events, skipped

def summarize(rows):
    total = len(rows)
    if not total:
        raise ValueError("Нет запросов для отчёта")
    codes = Counter(r["status_code"] for r in rows)
    delays = sorted(r["latency_ms"] for r in rows)
    ok = [r for r in rows if r["status_code"] == 200]
    reviewed = sum(r["requires_review"] for r in ok)
    return {
        "requests": total,
        "http_status": dict(sorted(codes.items())),
        "client_error_pct": round(100 * sum(n for c, n in codes.items() if 400 <= c < 500) / total, 2),
        "server_error_pct": round(100 * sum(n for c, n in codes.items() if c >= 500) / total, 2),
        "mean_latency_ms": round(mean(delays), 3),
        "p95_latency_ms": delays[ceil(total * 0.95) - 1],
        "predictions": len(ok),
        "review_count": reviewed,
        "review_pct": round(100 * reviewed / len(ok), 2) if ok else None,
        "mean_confidence": round(mean(r["confidence"] for r in ok), 4) if ok else None,
        "categories": dict(Counter(r["category"] for r in ok)),
        "model_versions": dict(Counter(str(r.get("model_version") or "unknown") for r in rows))
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type = Path, default = DEFAULT_LOG)
    parser.add_argument("--last", type = int, help = "Последние N записей")
    args = parser.parse_args()
    if args.last is not None and args.last < 1:
        parser.error("--last должен быть положительным")
    rows, skipped = read_events(args.log)
    if not rows:
        parser.error(f"Нет корректных записей в {args.log}. Пропущено строк: {skipped}")
    report = summarize(rows[-args.last:] if args.last else rows)
    report["skipped_lines_in_files"] = skipped
    print(json.dumps(report, indent = 2, ensure_ascii = False))

import hashlib
import json
import os
from pathlib import Path
from uuid import UUID
import httpx

EVAL = Path(__file__).resolve().parents[1] / "eval"

def check(ok, message):
    if not ok:
        raise RuntimeError(message)

def main():
    rules = json.loads((EVAL / "rules.json").read_text(encoding = "utf-8-sig"))
    threshold = json.loads((EVAL / "review_policy.json").read_text(encoding = "utf-8-sig"))["confidence_threshold"]
    raw = (EVAL / (rules["version"] + ".jsonl")).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == rules["sha256"], "Проверь SHA-256 eval")
    cases = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    url = os.getenv("API_URL", "http://127.0.0.1:8000")
    with httpx.Client(base_url = url, timeout = 15, trust_env = False) as client:
        health = client.get("/health")
        health.raise_for_status()
        check(health.json()["status"] == "ok", "Сервис не готов")
        response = client.get("/version")
        response.raise_for_status()
        version = response.json()
        print("Модель:", version["model_name"], "версия:", version["model_version"])
        print("Training Run ID:", version["training_run_id"])
        check(version["confidence_threshold"] == threshold, "Порог отличается от review_policy.json")
        ids = set()
        correct = rejected = 0
        for case in cases:
            r = client.post("/predict", json = case["input"])
            check(r.status_code == case["status"], f"{case['id']}: HTTP {r.status_code}")
            if case["status"] == 422:
                rejected += 1
                continue
            data = r.json()
            request_id = UUID(data["request_id"])
            check(request_id not in ids, "Повторяется request_id")
            ids.add(request_id)
            check(data["model_version"] == version["model_version"], "Версия изменилась")
            p = data["confidence"]
            check(0 <= p <= 1 and data["requires_review"] == (p < threshold), "Проверь порог")
            if data["category"] == case["expected"]:
                correct += 1
            else:
                print(case["id"], "предсказано:", data["category"])
        print(f"Верных категорий: {correct}/{len(ids)}")
        print(f"HTTP 422: {rejected}/{rules['invalid_required']}")
        check(correct >= rules["eval_min_correct"] and rejected == rules["invalid_required"],
              "Проверка API не пройдена")
        print("API: PASS")

if __name__ == "__main__":
    main()

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "KazanExpress_v2.csv"
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)

def main():
    print("SHA-256:", hashlib.sha256(DATA.read_bytes()).hexdigest())
    df = pd.read_csv(DATA, encoding = "utf-8-sig", dtype = {"group_id": str})
    dev = df.loc[df["split"] == "dev"]
    x, y, groups = dev["title"], dev["category"], dev["group_id"]
    if groups.isna().any() or groups.isin(df.loc[df["split"] == "test", "group_id"]).any():
        raise ValueError("Проверь group_id и разделение dev/test")
    model = make_pipeline(TfidfVectorizer(analyzer = "char_wb", ngram_range = (3, 5), min_df = 2), LogisticRegression(max_iter = 500, random_state = 42))
    cv = StratifiedGroupKFold(n_splits = 3, shuffle = True, random_state = 42)
    folds = list(cv.split(x, y, groups))
    probabilities = cross_val_predict(model, x, y, cv = folds, method = "predict_proba")
    confidence = probabilities.max(axis = 1)
    predictions = np.unique(y)[probabilities.argmax(axis = 1)]
    errors = predictions != y.to_numpy()
    print(f"Dev: {len(y)}, ошибок: {errors.sum()}, Macro F1: {f1_score(y, predictions, average = 'macro'):.6f}")
    rows = []
    for threshold in THRESHOLDS:
        auto = confidence >= threshold
        count = int(auto.sum())
        wrong = int(errors[auto].sum())
        rows.append({
            "threshold": threshold,
            "auto_count": count,
            "review_count": len(y) - count,
            "auto_errors": wrong,
            "coverage_pct": 100 * count / len(y),
            "selective_accuracy_pct": 100 * (count - wrong) / count if count else np.nan,
            "review_rate_pct": 100 * (len(y) - count) / len(y)
        })
    result = pd.DataFrame(rows)
    print(result.round(2).to_string(index = False))
    path = ROOT / "reports" / "threshold_analysis.csv"
    path.parent.mkdir(exist_ok = True)
    result.to_csv(path, index = False, encoding = "utf-8-sig", sep = ";", lineterminator = "\n")
    print("Отчёт сохранён:", path)

if __name__ == "__main__":
    main()

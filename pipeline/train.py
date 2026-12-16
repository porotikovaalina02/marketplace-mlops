from pathlib import Path
import mlflow
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score, recall_score)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT_DIR / "data" / "processed" / "KazanExpress_v2.csv"
REPORTS_DIR = ROOT_DIR / "reports"
RANDOM_STATE = 42
N_SPLITS = 3

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "KazanExpress Classification"

def setup_mlflow():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    print("Сервер MLflow:", mlflow.get_tracking_uri())
    print("Название эксперимента:", experiment.name)
    print("ID эксперимента:", experiment.experiment_id)
    print("Хранилище артефактов:", experiment.artifact_location)

def load_data():
    df = pd.read_csv(DATA_FILE, encoding = "utf-8-sig", dtype = {"group_id": str})
    dev = df[df["split"] == "dev"].copy()
    test = df[df["split"] == "test"].copy()
    print("Размер исходного датасета:", df.shape)
    print("Размер dev:", dev.shape)
    print("Размер test:", test.shape)
    print("Распределение категорий в dev:")
    print(dev["category"].value_counts())
    X = dev["title"]
    y = dev["category"]
    groups = dev["group_id"]
    print("Количество уникальных групп:", groups.nunique())
    return X, y, groups

def create_folds(X, y, groups):
    cv = StratifiedGroupKFold(n_splits = N_SPLITS, shuffle = True, random_state = RANDOM_STATE)
    folds = list(cv.split(X, y, groups))
    print("Кросс-валидация:")
    for fold, (train_idx, val_idx) in enumerate(folds, start = 1):
        train_groups = set(groups.iloc[train_idx])
        val_groups = set(groups.iloc[val_idx])
        overlap = train_groups & val_groups
        print(f"Фолд {fold}")
        print("Размер обучающей выборки:", len(train_idx))
        print("Размер валидационной выборки:", len(val_idx))
        print("Пересечение групп:", len(overlap))
        print("Распределение категорий в валидационной выборке:")
        print(y.iloc[val_idx].value_counts())
        if overlap:
            raise ValueError("Обнаружено пересечение групп!")
    return folds

def build_baseline():
    model = make_pipeline(
        TfidfVectorizer(), LogisticRegression(max_iter = 500, random_state = RANDOM_STATE))
    return model

def build_candidate():
    model = make_pipeline(
        TfidfVectorizer(analyzer = "char_wb", ngram_range = (3, 5), min_df = 2),
        LogisticRegression(max_iter = 500, random_state = RANDOM_STATE)
    )
    return model

def evaluate_model(model, X, y, folds):
    print("Запускаем кросс-валидацию...")
    oof_predictions = cross_val_predict(model, X, y, cv = folds, method = "predict")
    macro_f1 = f1_score(y, oof_predictions, average = "macro")
    labels = sorted(y.unique())
    recall = recall_score(y, oof_predictions, labels = labels, average = None, zero_division = 0)
    recall_by_category = dict(zip(labels, recall))
    min_recall = min(recall_by_category.values())
    errors = (y != oof_predictions).sum()
    print("Результаты кросс-валидации:")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Минимальный Recall: {min_recall:.4f}")
    print(f"Количество предсказаний: {len(oof_predictions)}")
    print(f"Количество ошибок: {errors}")
    print("Recall по категориям:")
    for category, score in recall_by_category.items():
        print(f"{category}: {score:.4f}")
    print("Отчёт о качестве классификации:")
    print(classification_report(y, oof_predictions, digits = 4, zero_division = 0))
    return oof_predictions, macro_f1, recall_by_category

def plot_confusion_matrix(y, predictions, model_name):
    labels = sorted(y.unique())
    cm = confusion_matrix(y, predictions, labels = labels)
    fig, ax = plt.subplots(figsize = (13, 9))
    display = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels = labels)
    display.plot(ax = ax, cmap = "Blues", values_format = "d", xticks_rotation = 45, colorbar = False)
    ax.set_title(f"Матрица ошибок — {model_name}", fontsize = 15)
    ax.set_xlabel("Предсказанная категория", fontsize = 12)
    ax.set_ylabel("Фактическая категория", fontsize = 12)
    plt.setp(ax.get_xticklabels(), ha = "right")
    plt.tight_layout()
    return fig

def analyze_errors(X, y, baseline_predictions, candidate_predictions):
    results = pd.DataFrame({"title": X, "actual": y, "baseline": baseline_predictions, "candidate": candidate_predictions})
    baseline_error = results["actual"] != results["baseline"]
    candidate_error = results["actual"] != results["candidate"]
    both_wrong = results[baseline_error & candidate_error]
    improved = results[baseline_error & ~candidate_error]
    worsened = results[~baseline_error & candidate_error]
    both_correct = results[~baseline_error & ~candidate_error]
    print("Анализ ошибок:")
    print("Обе модели правы:", len(both_correct))
    print("Обе модели ошиблись:", len(both_wrong))
    print("Candidate исправила ошибку Baseline:", len(improved))
    print("Candidate допустила новую ошибку:", len(worsened))
    results["error_type"] = "both_correct"
    results.loc[baseline_error & candidate_error, "error_type"] = "both_wrong"
    results.loc[baseline_error & ~candidate_error, "error_type"] = "improved"
    results.loc[~baseline_error & candidate_error, "error_type"] = "worsened"
    errors = results[baseline_error | candidate_error].copy()
    REPORTS_DIR.mkdir(parents = True, exist_ok = True)
    errors.to_csv(REPORTS_DIR / "error_analysis.csv", index = False, encoding = "utf-8-sig", sep = ";")
    print("Количество товаров для анализа:", len(errors))
    print("Результаты анализа ошибок сохранены")
    return results

if __name__ == "__main__":
    setup_mlflow()
    X, y, groups = load_data()
    folds = create_folds(X, y, groups)
    baseline = build_baseline()
    candidate = build_candidate()
    print("BASELINE: Word TF-IDF + Logistic Regression")
    baseline_predictions, baseline_f1, baseline_recall = evaluate_model(baseline, X, y, folds)
    print("CANDIDATE: Char TF-IDF + Logistic Regression")
    candidate_predictions, candidate_f1, candidate_recall = evaluate_model(candidate, X, y, folds)
    print("Сравнение моделей:")
    print(f"Baseline Macro F1: {baseline_f1:.4f}")
    print(f"Candidate Macro F1: {candidate_f1:.4f}")
    print(f"Разница Macro F1: {candidate_f1 - baseline_f1:+.4f}")
    baseline_fig = plot_confusion_matrix(y, baseline_predictions, "Baseline")
    candidate_fig = plot_confusion_matrix(y, candidate_predictions, "Candidate")
    results = analyze_errors(X, y, baseline_predictions, candidate_predictions)
    #plt.show()
import mlflow.sklearn
from mlflow.models import infer_signature
from time import perf_counter
import hashlib
import json
import subprocess
from pathlib import Path
import mlflow
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score, precision_score, recall_score)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT_DIR / "data" / "processed" / "KazanExpress_v2.csv"
REPORTS_DIR = ROOT_DIR / "reports"
EVAL_FILE = ROOT_DIR / "eval" / "v1.jsonl"
RULES_FILE = ROOT_DIR / "eval" / "rules.json"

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

def get_metadata():
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd = ROOT_DIR, text = True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd = ROOT_DIR, text = True).strip())
    dataset_sha256 = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
    eval_sha256 = hashlib.sha256(EVAL_FILE.read_bytes()).hexdigest()
    with open(RULES_FILE, encoding="utf-8") as file:
        rules = json.load(file)
    if eval_sha256 != rules["sha256"]:
        raise ValueError("Контрольная сумма eval-набора не совпадает!")
    metadata = {
        "git_commit": git_commit,
        "git_dirty": str(git_dirty),
        "dataset_version": "v2",
        "dataset_sha256": dataset_sha256,
        "eval_version": rules["version"],
        "eval_sha256": eval_sha256
    }
    return metadata

def load_data():
    df = pd.read_csv(DATA_FILE, encoding = "utf-8-sig", dtype = {"group_id": str})
    dev = df[df["split"] == "dev"].copy()
    test = df[df["split"] == "test"].copy()
    if df["group_id"].isna().any():
        raise ValueError("Обнаружены пропущенные group_id!")
    if set(dev["group_id"]) & set(test["group_id"]):
        raise ValueError("Обнаружено пересечение групп между dev и test!")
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

def create_mlflow_dataset(X, y, groups):
    dev = pd.DataFrame({"title": X, "category": y, "group_id": groups})
    dataset = mlflow.data.from_pandas(dev, source = DATA_FILE.as_uri(), name = "KazanExpress_v2_dev", targets = "category")
    return dataset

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

def fit_and_log_model(model, X, y, run_name):
    print("Обучаем модель на всей dev-выборке...")
    start_time = perf_counter()
    model.fit(X, y)
    fit_time = perf_counter() - start_time
    mlflow.log_metric("final_fit_seconds", fit_time)
    input_example = X.iloc[:5].to_numpy(dtype=str)
    predictions = model.predict(input_example)
    signature = infer_signature(input_example, predictions)
    model_info = mlflow.sklearn.log_model(sk_model = model, name = run_name, signature = signature, input_example = input_example)
    mlflow.set_tag("model_uri", model_info.model_uri)
    print(f"Время обучения: {fit_time:.2f} сек.")
    print("Модель сохранена:", model_info.model_uri)
    loaded_model = mlflow.sklearn.load_model(model_info.model_uri)
    loaded_predictions = loaded_model.predict(input_example)
    if not (predictions == loaded_predictions).all():
        raise ValueError("Предсказания после загрузки модели изменились")
    print("Проверка загрузки модели пройдена")

def run_experiment(model, run_name, X, y, folds, metadata, dataset):
    with mlflow.start_run(run_name = run_name) as run:
        print(f"Запуск эксперимента: {run_name}")
        print("Run ID:", run.info.run_id)
        mlflow.set_tags(metadata)
        mlflow.log_input(dataset, context = "training")
        vectorizer = model.named_steps["tfidfvectorizer"]
        classifier = model.named_steps["logisticregression"]
        mlflow.log_params({
            "model": type(classifier).__name__,
            "vectorizer": type(vectorizer).__name__,
            "analyzer": vectorizer.analyzer,
            "ngram_range": str(vectorizer.ngram_range),
            "min_df": vectorizer.min_df,
            "max_iter": classifier.max_iter,
            "C": classifier.C,
            "solver": classifier.solver,
            "random_state": classifier.random_state,
            "n_splits": N_SPLITS,
            "cv_method": "StratifiedGroupKFold",
            "dev_size": len(X)
        })
        start_time = perf_counter()
        predictions, macro_f1, recall_by_category = evaluate_model(model, X, y, folds)
        cv_time = perf_counter() - start_time
        mlflow.log_metrics({
            "dev_macro_f1": macro_f1,
            "dev_accuracy": accuracy_score(y, predictions),
            "dev_macro_precision": precision_score(y, predictions, average = "macro", zero_division = 0),
            "dev_macro_recall": recall_score(y, predictions, average = "macro", zero_division = 0),
            "dev_min_recall": min(recall_by_category.values()),
            "dev_errors": int((y != predictions).sum()),
            "cv_time_seconds": cv_time
        })
        log_artifacts(y, predictions, run_name)
        fit_and_log_model(model, X, y, run_name)
        print(f"Время кросс-валидации: {cv_time:.2f} сек.")
        print("Результаты сохранены в MLflow")
        return predictions, macro_f1, recall_by_category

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

def log_artifacts(y, predictions, run_name):
    fig = plot_confusion_matrix(y, predictions, run_name)
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close(fig)
    report = classification_report(y, predictions, output_dict = True, zero_division = 0)
    mlflow.log_dict(report, "classification_report.json")
    report_text = classification_report(y, predictions, digits = 4, zero_division = 0)
    mlflow.log_text(report_text, "classification_report.txt")
    mlflow.log_artifact(str(RULES_FILE), artifact_path = "eval")
    mlflow.log_artifact(str(EVAL_FILE), artifact_path = "eval")
    print("Артефакты успешно сохранены в MLflow")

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
    errors.to_csv(REPORTS_DIR / "error_analysis.csv", index = False, encoding = "utf-8-sig", sep = ";", lineterminator = "\n")
    print("Количество товаров для анализа:", len(errors))
    print("Результаты анализа ошибок сохранены")
    return results

if __name__ == "__main__":
    setup_mlflow()
    metadata = get_metadata()
    print("Метаданные эксперимента:")
    for key, value in metadata.items():
        print(f"{key}: {value}")
    X, y, groups = load_data()
    dataset = create_mlflow_dataset(X, y, groups)
    folds = create_folds(X, y, groups)
    baseline = build_baseline()
    candidate = build_candidate()
    baseline_predictions, baseline_f1, baseline_recall = run_experiment(baseline, "baseline_word_tfidf", X, y, folds, metadata, dataset)
    candidate_predictions, candidate_f1, candidate_recall = run_experiment(candidate, "candidate_char_tfidf", X, y, folds, metadata, dataset)
    print("Сравнение моделей:")
    print(f"Baseline Macro F1: {baseline_f1:.4f}")
    print(f"Candidate Macro F1: {candidate_f1:.4f}")
    print(f"Разница Macro F1: {candidate_f1 - baseline_f1:+.4f}")
    results = analyze_errors(X, y, baseline_predictions, candidate_predictions)
import hashlib
import json
import re
import shutil
from pathlib import Path
from urllib.request import urlopen
import pandas as pd
import zstandard as zstd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RAW_FILE = RAW_DIR / "products.json.zst"
PROCESSED_FILE = PROCESSED_DIR / "KazanExpress_v2.csv"

RANDOM_STATE = 42
N_PER_CLASS = 1500
TEST_SIZE = 0.2

CATEGORIES = ["Кабели", "Адаптеры и переходники", "Внешние аккумуляторы", "Сетевые зарядные устройства",
"Автомобильные зарядные устройства", "Проводные наушники", "Беспроводные наушники"]

DATASET_VERSION = "7a70d41fb50f86bc07ab59bc68bbcfbde652d12f"
DATASET_URL = (
    "https://huggingface.co/datasets/nyuuzyou/ke-products/"
    f"resolve/{DATASET_VERSION}/products.json.zst"
)
RAW_SHA256 = "151a00955aa3b69662ea5948bff251c96f4172b8a8d1893cc4366fbab2fbc575"
PROCESSED_SHA256 = "a0d37003544d29b8aecfb1bb82372c5def1e8b5b2b66e8b319fc91b0521ebd96"

def calculate_sha256(file_path):
    with open(file_path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def download_data():
    RAW_DIR.mkdir(parents = True, exist_ok = True)
    if RAW_FILE.exists():
        print("Исходный датасет уже существует")
        if calculate_sha256(RAW_FILE) != RAW_SHA256:
            raise ValueError("Контрольная сумма исходного файла не совпадает")
        print("Контрольная сумма совпадает")
        return
    print("Загрузка датасета с Hugging Face...")
    temp_file = RAW_FILE.with_suffix(".part")
    try:
        with urlopen(DATASET_URL, timeout=120) as response:
            with open(temp_file, "wb") as file:
                shutil.copyfileobj(response, file)
        if calculate_sha256(temp_file) != RAW_SHA256:
            raise ValueError("Контрольная сумма скачанного файла не совпадает")
        temp_file.replace(RAW_FILE)
        print("Датасет успешно загружен")
        print("Контрольная сумма совпадает")
    finally:
        temp_file.unlink(missing_ok = True)

def load_data():
    print("Чтение исходного датасета...")
    columns = ["id", "title", "category", "parent_category"]
    def read_products():
        with zstd.open(RAW_FILE, "rt", encoding = "utf-8") as file:
            for line in file:
                item = json.loads(line)
                yield tuple(item.get(col) for col in columns)
    df = pd.DataFrame.from_records(read_products(), columns = columns)
    print("Датасет успешно прочитан")
    print("Размер датасета:", df.shape)
    return df

def clean_data(df):
    print("Очищаем данные...")
    df = df.copy()
    for col in ["title", "category", "parent_category"]:
        df[col] = df[col].fillna("").str.strip()
    print("Пустых названий:", (df["title"] == "").sum())
    print("Пустых категорий:", (df["category"] == "").sum())
    df = df[(df["title"] != "") & (df["category"] != "")].copy()
    print("После удаления пустых значений:", len(df))
    df["key"] = (df["title"].str.lower().str.replace(r"\s+", " ", regex = True))
    n_before = len(df)
    df = df.drop_duplicates(subset = ["key", "category"])
    print("Удалено дубликатов:", n_before - len(df))
    print("После удаления дубликатов:", len(df))
    conflicts = df.loc[df["key"].duplicated(keep=False), "key"].unique()
    print("Названий с противоречивой разметкой:", len(conflicts))
    df = df[~df["key"].isin(conflicts)].copy()
    df = df.drop(columns = ["key"])
    print("Итоговый размер после очистки:", df.shape)
    return df

def filter_categories(df):
    print("Отбираем категории...")
    df = df[df["category"].isin(CATEGORIES)].copy()
    df = df[["id", "title", "category"]].copy()
    print("Количество товаров:", len(df))
    print("Количество категорий:", df["category"].nunique())
    print("\nРаспределение товаров по категориям:")
    print(df["category"].value_counts())
    return df

def get_group_key(title):
    colors = r"черн|белы|бела|серый|серебрист|розов|синий|красны|зелен|золотист|голубо|black|white|gold|blue|green|pink|gray|grey|silver"
    title = title.lower().replace("ё", "е")
    tokens = re.findall(r"[a-zа-я]+", title)
    words = [word for word in tokens if not re.match(colors, word)]
    return " ".join(words[:6]) or " ".join(tokens)

def add_group_id(df):
    print("Формируем группы товаров...")
    df = df.copy()
    group_keys = df["title"].apply(get_group_key)
    df["group_id"] = group_keys.apply(lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest()[:16])
    print("Количество товаров:", len(df))
    print("Количество уникальных групп:", df["group_id"].nunique())
    group_sizes = df["group_id"].value_counts()
    print("Групп с несколькими товарами:", (group_sizes > 1).sum())
    return df

def split_data(df):
    print("Разделяем данные на dev и test...")
    df = df.copy()
    df["split"] = df["group_id"].apply(lambda x: "test" if int(x, 16) % 5 == 0 else "dev")
    print("\nРаспределение товаров до балансировки:")
    print(pd.crosstab(df["category"], df["split"]))
    return df

def balance_data(df):
    print("Балансировка классов...")
    n_test = int(N_PER_CLASS * TEST_SIZE)
    n_dev = N_PER_CLASS - n_test
    parts = []
    for split, size in [("dev", n_dev), ("test", n_test)]:
        for category in CATEGORIES:
            block = df[(df["category"] == category) & (df["split"] == split)]
            if len(block) < size:
                raise ValueError(f"Недостаточно товаров в категории {category} для выборки {split}")
            sample = block.sample(n = size, random_state = RANDOM_STATE)
            parts.append(sample)
    result = pd.concat(parts)
    result = result.sort_values("id").reset_index(drop = True)
    print("\nРаспределение товаров после балансировки:")
    print(pd.crosstab(result["category"], result["split"]))
    print("\nИтоговый размер датасета:", result.shape)
    return result

def validate_data(df):
    print("Проверяем подготовленные данные...")
    expected_size = N_PER_CLASS * len(CATEGORIES)
    if len(df) != expected_size:
        raise ValueError("Некорректный размер датасета")
    if df.isna().any().any():
        raise ValueError("Обнаружены пропущенные значения")
    if not df["id"].is_unique:
        raise ValueError("Обнаружены дубликаты ID")
    if not df["category"].value_counts().eq(N_PER_CLASS).all():
        raise ValueError("Нарушен баланс классов")
    dev_groups = set(df.loc[df["split"] == "dev", "group_id"])
    test_groups = set(df.loc[df["split"] == "test", "group_id"])
    intersection = dev_groups & test_groups
    print("Количество групп в dev:", len(dev_groups))
    print("Количество групп в test:", len(test_groups))
    print("Количество пересекающихся групп:", len(intersection))
    if intersection:
        raise ValueError("Обнаружено пересечение групп dev и test")
    print("Все проверки успешно пройдены")

def save_data(df):
    print("Сохраняем обработанный датасет...")
    PROCESSED_DIR.mkdir(parents = True, exist_ok = True)
    temp_file = PROCESSED_FILE.with_suffix(".tmp")
    try:
        df.to_csv(temp_file, index = False, encoding = "utf-8-sig", lineterminator = "\n")
        file_hash = calculate_sha256(temp_file)
        print("SHA-256 обработанного датасета:", file_hash)
        if file_hash != PROCESSED_SHA256:
            raise ValueError("Контрольная сумма обработанного датасета не совпадает с ожидаемой")
        print("Контрольная сумма совпадает")
        temp_file.replace(PROCESSED_FILE)
        print("Датасет успешно сохранен:", PROCESSED_FILE)
    finally:
        temp_file.unlink(missing_ok = True)

def main():
    download_data()
    df = load_data()
    df = clean_data(df)
    df = filter_categories(df)
    df = add_group_id(df)
    df = split_data(df)
    df = balance_data(df)
    validate_data(df)
    save_data(df)
    print("Подготовка данных успешно завершена")

if __name__ == "__main__":
    main()
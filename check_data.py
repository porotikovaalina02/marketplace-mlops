import pandas as pd
import sklearn
import zstandard

print("pandas:", pd.__version__)
print("scikit-learn:", sklearn.__version__)
print("zstandard:", zstandard.__version__)

df = pd.read_csv("data/processed/KazanExpress_v2.csv")

print("\nРазмер датасета:", df.shape)
print("\nПервые пять строк:", df.head())
print("\nРаспределение категорий:", df["category"].value_counts())
print("\nРазделение на dev и test:", df["split"].value_counts())
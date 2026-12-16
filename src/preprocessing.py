import os
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Tekrar üretilebilirlik için proje genelinde sabit seed
RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "online_shoppers_intention.csv"
INCLUDE_PAGE_VALUES = os.environ.get("ML_INCLUDE_PAGE_VALUES") == "1"
OUTPUT_DIR = BASE_DIR / "outputs"
if INCLUDE_PAGE_VALUES:
    OUTPUT_DIR = OUTPUT_DIR / "with_pagevalues"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Varsayılan olarak, tahmin anındaki kökeni doğrulanamayan PageValues dışarıda.
NUM_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "BounceRates",
    "ExitRates",
    "SpecialDay",
]
if INCLUDE_PAGE_VALUES:
    NUM_COLS.insert(-1, "PageValues")

# 7 kategorik özellik (sayısal kodlu nominal alanlar dâhil)
CAT_COLS = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]


def load_data(csv_path: Path = DATA_PATH):
    """Veriyi okur, tekrarlı satırları temizler ve hedefleri X'ten izole eder."""
    df_raw = pd.read_csv(csv_path)

    # Split öncesi birebir tekrarlı satırları çıkar (eğitim-test sızıntısını önler)
    df = df_raw.drop_duplicates().reset_index(drop=True)

    # Sayısal kodlu kategorik sütunları (OperatingSystems, Browser, Region, TrafficType)
    # ve mantıksal Weekend sütununu metne çeviriyoruz ki sayısal büyüklük varsayılmasın
    for col in CAT_COLS:
        df[col] = df[col].astype(str)

    y_clf = df["Revenue"].astype(int)          # Sınıflandırma hedefi (0: Hayır, 1: Evet)
    y_reg = df["ProductRelated_Duration"]      # Regresyon hedefi (saniye cinsinden süre)
    X = df[NUM_COLS + CAT_COLS].copy()         # İki hedef de girdilerden hariç

    return df_raw, df, X, y_clf, y_reg


def make_preprocessor():
    """Pipeline içinde yalnız eğitim kümesinden fit edilecek ön işleyici."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )


def make_split_indices(y_classification, test_size: float = 0.20):
    """Return one shared, classification-stratified split for every task."""
    row_indices = np.arange(len(y_classification))
    return train_test_split(
        row_indices,
        test_size=test_size,
        stratify=np.asarray(y_classification),
        random_state=RANDOM_STATE,
    )

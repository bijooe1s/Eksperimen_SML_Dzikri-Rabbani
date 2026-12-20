import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY_COLS = ["sex", "fbs", "exang"]
CATEGORICAL_COLS = ["cp", "restecg", "slope"]
DROP_HIGH_MISSING_COLS = ["ca", "thal"]


def load_raw_dataset(raw_path: Path) -> pd.DataFrame:
    """Memuat dataset mentah Heart Disease dari file CSV."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset mentah tidak ditemukan di: {raw_path}")
    return pd.read_csv(raw_path)


def clean_base_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan target biner, duplikat, nilai nol tidak valid, dan kolom missing >50%."""
    cleaned = df.copy()
    cleaned["target"] = (cleaned["num"] > 0).astype(int)
    cleaned = cleaned.drop(columns=["num"])

    # Nilai 0 pada tekanan darah dan kolesterol merupakan missing value terselubung.
    for col in ["trestbps", "chol"]:
        cleaned[col] = cleaned[col].replace(0, np.nan)

    cleaned = cleaned.drop(
        columns=[c for c in DROP_HIGH_MISSING_COLS if c in cleaned.columns]
    )
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Melakukan binning fitur usia ke dalam empat kelompok kategorikal."""
    result = df.copy()
    result["age_group"] = pd.cut(
        result["age"],
        bins=[0, 39, 54, 64, 120],
        labels=["young", "middle_aged", "senior", "elderly"],
    ).astype(str)
    return result


def preprocess_dataset(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Menjalankan seluruh tahapan preprocessing dan mengembalikan train & test DataFrame."""
    cleaned = clean_base_dataframe(df)

    X = cleaned.drop(columns=["target"])
    y = cleaned["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train = X_train.copy()
    X_test = X_test.copy()

    # 1. Imputasi missing value menggunakan statistik data latih (mencegah data leakage).
    for col in NUMERIC_COLS:
        median_val = X_train[col].median()
        X_train[col] = X_train[col].fillna(median_val)
        X_test[col] = X_test[col].fillna(median_val)

    for col in BINARY_COLS + CATEGORICAL_COLS:
        mode_val = X_train[col].mode(dropna=True)[0]
        X_train[col] = X_train[col].fillna(mode_val)
        X_test[col] = X_test[col].fillna(mode_val)

    # 2. Penanganan outlier menggunakan IQR clipping berbasis data latih.
    for col in NUMERIC_COLS:
        q1 = X_train[col].quantile(0.25)
        q3 = X_train[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        X_train[col] = X_train[col].clip(lower=lower, upper=upper)
        X_test[col] = X_test[col].clip(lower=lower, upper=upper)

    # 3. Binning usia sebelum standardisasi fitur numerik.
    X_train = add_age_group(X_train)
    X_test = add_age_group(X_test)

    # 4. Encoding fitur kategorikal dengan OneHotEncoder.
    cat_features = CATEGORICAL_COLS + ["age_group"]
    for col in CATEGORICAL_COLS:
        X_train[col] = X_train[col].astype(int).astype(str)
        X_test[col] = X_test[col].astype(int).astype(str)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoded_train = encoder.fit_transform(X_train[cat_features])
    encoded_test = encoder.transform(X_test[cat_features])
    encoded_cols = list(encoder.get_feature_names_out(cat_features))

    # 5. Standardisasi fitur numerik.
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(X_train[NUMERIC_COLS])
    scaled_test = scaler.transform(X_test[NUMERIC_COLS])

    train_processed = pd.concat(
        [
            pd.DataFrame(scaled_train, columns=NUMERIC_COLS, index=X_train.index),
            X_train[BINARY_COLS].astype(int),
            pd.DataFrame(encoded_train, columns=encoded_cols, index=X_train.index),
            y_train.rename("target"),
        ],
        axis=1,
    ).reset_index(drop=True)

    test_processed = pd.concat(
        [
            pd.DataFrame(scaled_test, columns=NUMERIC_COLS, index=X_test.index),
            X_test[BINARY_COLS].astype(int),
            pd.DataFrame(encoded_test, columns=encoded_cols, index=X_test.index),
            y_test.rename("target"),
        ],
        axis=1,
    ).reset_index(drop=True)

    return train_processed, test_processed


def save_preprocessed_data(
    train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path
) -> Tuple[Path, Path]:
    """Menyimpan dataset hasil preprocessing ke folder tujuan."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    return train_path, test_path


def run_pipeline(raw_path: Path, output_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Menjalankan pipeline otomatisasi preprocessing dari awal sampai penyimpanan."""
    raw_df = load_raw_dataset(raw_path)
    train_df, test_df = preprocess_dataset(raw_df)
    train_path, test_path = save_preprocessed_data(train_df, test_df, output_dir)
    print(f"Preprocessing selesai. Train: {train_df.shape} -> {train_path}")
    print(f"Preprocessing selesai. Test : {test_df.shape} -> {test_path}")
    return train_df, test_df


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Otomatisasi preprocessing dataset Heart Disease."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=base_dir / "heart_disease_raw" / "heart_disease_raw.csv",
        help="Path file CSV dataset mentah.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "heart_disease_preprocessing",
        help="Direktori output dataset hasil preprocessing.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.raw_path, args.output_dir)

"""
automate_Okky-Puspaningrum.py
Otomatisasi preprocessing dataset Water Potability.

Tahapan SAMA PERSIS dengan notebook Eksperimen_Okky-Puspaningrum.ipynb:
  1. Memuat dataset mentah
  2. Menghapus data duplikat
  3. Train/test split (stratified, 80:20)
  4. Imputasi missing value dengan median (fit pada data latih)
  5. Penanganan outlier dengan IQR clipping (batas dihitung dari data latih)
  6. Standarisasi fitur dengan StandardScaler (fit pada data latih)
  7. Menyimpan data siap latih + parameter preprocessing

Contoh penggunaan:
  python automate_Okky-Puspaningrum.py \
      --input ../water_potability_raw/water_potability.csv \
      --output water_potability_preprocessing
"""
import argparse
import json
import os

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "Potability"
TEST_SIZE = 0.2
RANDOM_STATE = 42
IQR_FACTOR = 1.5


def load_data(path: str) -> pd.DataFrame:
    """Langkah 1: memuat dataset mentah."""
    df = pd.read_csv(path)
    print(f"[load] {path} -> {df.shape[0]} baris, {df.shape[1]} kolom")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Langkah 2: menghapus data duplikat."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[duplikat] dihapus: {before - len(df)}")
    return df


def split_data(df: pd.DataFrame):
    """Langkah 3: train/test split stratified."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def fit_params(X_train: pd.DataFrame) -> dict:
    """Langkah 4-6: menghitung parameter preprocessing dari DATA LATIH saja
    (mencegah data leakage)."""
    median = X_train.median()
    imputed = X_train.fillna(median)

    q1, q3 = imputed.quantile(0.25), imputed.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - IQR_FACTOR * iqr, q3 + IQR_FACTOR * iqr

    clipped = imputed.clip(lower=lower, upper=upper, axis=1)
    mean, std = clipped.mean(), clipped.std(ddof=0)

    return {
        "features": list(X_train.columns),
        "median": median.to_dict(),
        "lower": lower.to_dict(),
        "upper": upper.to_dict(),
        "mean": mean.to_dict(),
        "std": std.to_dict(),
    }


def apply_params(X: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Menerapkan imputasi median -> IQR clipping -> standarisasi."""
    cols = params["features"]
    X = X[cols].astype(float)
    X = X.fillna(pd.Series(params["median"]))
    X = X.clip(
        lower=pd.Series(params["lower"]), upper=pd.Series(params["upper"]), axis=1
    )
    X = (X - pd.Series(params["mean"])) / pd.Series(params["std"])
    return X


def preprocess(df: pd.DataFrame):
    """Pipeline lengkap. Mengembalikan data yang siap dilatih."""
    df = remove_duplicates(df)
    X_train, X_test, y_train, y_test = split_data(df)
    params = fit_params(X_train)

    X_train = apply_params(X_train, params)
    X_test = apply_params(X_test, params)
    print(
        f"[selesai] train={X_train.shape}, test={X_test.shape}, "
        f"missing train={int(X_train.isna().sum().sum())}"
    )
    return X_train, X_test, y_train, y_test, params


def save_outputs(X_train, X_test, y_train, y_test, params, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    train = X_train.assign(**{TARGET: y_train.values})
    test = X_test.assign(**{TARGET: y_test.values})
    train.to_csv(os.path.join(output_dir, "water_potability_train.csv"), index=False)
    test.to_csv(os.path.join(output_dir, "water_potability_test.csv"), index=False)
    with open(os.path.join(output_dir, "preprocessing_params.json"), "w") as f:
        json.dump(params, f, indent=2)
    print(f"[simpan] hasil disimpan di: {output_dir}")


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Preprocessing otomatis Water Potability")
    ap.add_argument(
        "--input",
        default=os.path.join(base, "..", "water_potability_raw", "water_potability.csv"),
    )
    ap.add_argument(
        "--output", default=os.path.join(base, "water_potability_preprocessing")
    )
    args = ap.parse_args()

    df = load_data(args.input)
    X_train, X_test, y_train, y_test, params = preprocess(df)
    save_outputs(X_train, X_test, y_train, y_test, params, args.output)


if __name__ == "__main__":
    main()

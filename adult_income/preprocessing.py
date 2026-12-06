import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DATA_DIR

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education.num",
    "marital.status", "occupation", "relationship", "race", "sex",
    "capital.gain", "capital.loss", "hours.per.week", "native.country",
    "income",
]


def load_and_clean_adult_data(filepath: str | Path = DATA_DIR / "adult.data") -> pd.DataFrame:
    """Loads unzipped headerless UCI adult.data, strips spaces, deduplicates, and maps '?'."""
    df = pd.read_csv(filepath, header=None, names=COLUMNS, skipinitialspace=True)

    # 1. Drop exact duplicate records (32,561 -> 32,537)
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Map missing value marker '?' to explicit 'Unknown' symbol
    missing_cols = ["workclass", "occupation", "native.country"]
    for col in missing_cols:
        df[col] = df[col].replace("?", "Unknown")

    return df


def discretise_continuous_features(df: pd.DataFrame) -> pd.DataFrame:
    """Converts continuous numerical variables into symbolic bins using NumPy."""
    df = df.copy()

    # Age binning: <=25 Young, 26-55 PrimeWorking, >55 Senior
    age_conditions = [
        df["age"] <= 25,
        (df["age"] > 25) & (df["age"] <= 55),
        df["age"] > 55,
    ]
    df["AgeGroup"] = np.select(
        age_conditions, ["Young", "PrimeWorking", "Senior"], default="Unknown"
    )

    # Work hours binning: <40 PartTime, ==40 FullTime, >40 Overtime
    hours_conditions = [
        df["hours.per.week"] < 40,
        df["hours.per.week"] == 40,
        df["hours.per.week"] > 40,
    ]
    df["WorkHours"] = np.select(
        hours_conditions, ["PartTime", "FullTime", "Overtime"], default="Unknown"
    )

    # Capital gain binning: 0 None, 1-5000 ModerateGain, >5000 HighGain
    cap_conditions = [
        df["capital.gain"] == 0,
        (df["capital.gain"] > 0) & (df["capital.gain"] <= 5000),
        df["capital.gain"] > 5000,
    ]
    df["CapitalStatus"] = np.select(
        cap_conditions, ["None", "ModerateGain", "HighGain"], default="None"
    )

    return df


def stratified_train_test_split(
    df: pd.DataFrame, target_col: str = "income", test_ratio: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Performs a stratified split using only NumPy and Pandas (no sklearn)."""
    rng = np.random.default_rng(seed)
    train_indices = []
    test_indices = []

    # Sample proportionally within each target class ('<=50K' and '>50K')
    for _, group in df.groupby(target_col):
        indices = group.index.to_numpy()
        shuffled = rng.permutation(indices)
        n_test = int(np.round(len(shuffled) * test_ratio))

        test_indices.extend(shuffled[:n_test])
        train_indices.extend(shuffled[n_test:])

    # Shuffle the combined indices so classes are not grouped together
    train_df = df.loc[rng.permutation(train_indices)].reset_index(drop=True)
    test_df = df.loc[rng.permutation(test_indices)].reset_index(drop=True)

    return train_df, test_df


def row_to_working_memory(row: pd.Series) -> dict:
    """Converts a preprocessed row into initial facts for rule-based engines."""
    return {
        "AgeGroup": row["AgeGroup"],
        "WorkHours": row["WorkHours"],
        "CapitalStatus": row["CapitalStatus"],
        "education": row["education"],
        "marital.status": row["marital.status"],
        "occupation": row["occupation"],
        "workclass": row["workclass"],
        "native.country": row["native.country"],
    }


def main() -> None:
    """Clean, discretise and split the UCI Adult input."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--input", type=Path, default=DATA_DIR / "adult.data")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    symbolic = discretise_continuous_features(load_and_clean_adult_data(args.input))
    train, test = stratified_train_test_split(symbolic)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("cleaned", symbolic), ("train", train), ("test", test)):
        frame.to_csv(args.output_dir / f"adult_{name}.csv", index=False)
    print(f"Prepared {len(symbolic):,} records: {len(train):,} train / {len(test):,} test.")


if __name__ == "__main__":
    main()

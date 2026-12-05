"""
Data registration for the "Visit with Us" Wellness Tourism Package project.

The dataset is versioned inside the GitHub repository
(tourism_project/data/tourism.csv), so "registering" it means:
  1. confirm the file is present in the repo,
  2. validate its schema (expected columns, binary target, non-empty),
  3. print a short summary plus an MD5 fingerprint that identifies this data version.

The script exits with a non-zero status when the data is not usable, which stops
the GitHub Actions pipeline before any model is trained on bad data.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

DATA_PATH = Path("tourism_project/data/tourism.csv")
TARGET = "ProdTaken"

# Columns described in the data dictionary
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]


def file_md5(path: Path) -> str:
    """Fingerprint of the raw file, used as the dataset version id."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    # 1. The dataset must exist in the repository data folder
    if not DATA_PATH.exists():
        sys.exit(f"[ERROR] Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # 2. Schema validation
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"[ERROR] Missing expected columns: {missing}")
    if df.empty:
        sys.exit("[ERROR] Dataset is empty")
    target_values = set(df[TARGET].dropna().unique())
    if not target_values <= {0, 1}:
        sys.exit(f"[ERROR] Target '{TARGET}' must be binary (0/1), found {sorted(target_values)}")

    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]

    # 3. Summary
    print("=" * 60)
    print("DATASET REGISTRATION SUMMARY")
    print("=" * 60)
    print(f"File               : {DATA_PATH}")
    print(f"Version (MD5)      : {file_md5(DATA_PATH)}")
    print(f"Rows x Columns     : {df.shape[0]} x {df.shape[1]}")
    print(f"Expected columns   : all {len(EXPECTED_COLUMNS)} present")
    print(f"Extra columns      : {extra if extra else 'none'} (dropped during data prep)")
    print(f"Missing values     : {int(df.isna().sum().sum())}")
    print(f"Duplicate rows     : {int(df.drop(columns=['CustomerID'] + extra).duplicated().sum())} "
          "(ignoring ID/index columns)")
    print(f"Unique customers   : {df['CustomerID'].nunique()}")

    print("\nTarget distribution (ProdTaken):")
    counts = df[TARGET].value_counts().sort_index()
    for label, count in counts.items():
        print(f"  {label}: {count:5d} ({count / len(df):.1%})")

    print("\nNumeric columns:")
    numeric = df[[c for c in EXPECTED_COLUMNS if c not in ("CustomerID", TARGET)]].select_dtypes("number")
    print(numeric.describe().T[["mean", "min", "max"]].round(2).to_string())

    print("\nCategorical columns (levels):")
    for col in df.select_dtypes("object").columns:
        levels = df[col].value_counts().to_dict()
        print(f"  {col}: {levels}")

    print("\nDataset registered successfully.")


if __name__ == "__main__":
    main()

"""
Data preparation for the Wellness Tourism Package model.

1. Load the raw dataset directly from the repository data folder.
2. Clean it:
   - drop columns with no predictive value (row index and CustomerID),
   - fix inconsistent category labels ("Fe Male" -> "Female"),
   - remove duplicate customer records,
   - drop rows without a target value.
3. Split it into stratified train / test sets and save them locally as CSV files
   (Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv in the working directory).

In GitHub Actions these four files are uploaded as the `data-splits` workflow
artifact and downloaded by the model-training job.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"
DROP_COLUMNS = ["Unnamed: 0", "CustomerID"]  # row index + unique identifier
TEST_SIZE = 0.2
RANDOM_STATE = 42


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Remove identifier / index columns: unique per row, so they carry no signal
    # and would only let the model memorise individual customers.
    dropped = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=dropped)
    print(f"Dropped columns          : {dropped}")

    # Standardise text categories (strip stray spaces, fix the 'Fe Male' typo)
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()
    n_fixed = int((df["Gender"] == "Fe Male").sum())
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    print(f"Gender labels fixed      : {n_fixed} ('Fe Male' -> 'Female')")

    # A record without the target cannot be used for supervised learning.
    # Missing feature values (none in the current file) are imputed inside the
    # model pipeline, so the imputation is learned on training data only.
    n_before = len(df)
    df = df.dropna(subset=[TARGET])
    print(f"Rows without target      : {n_before - len(df)} removed")

    # Exact duplicate customer records would leak between train and test
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplicate rows removed   : {n_before - len(df)}")

    df[TARGET] = df[TARGET].astype(int)
    return df


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"Raw dataset shape        : {df.shape}")

    df = clean(df)
    print(f"Cleaned dataset shape    : {df.shape}")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Stratify so both splits keep the ~19% buyer ratio
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    Xtrain.to_csv("Xtrain.csv", index=False)
    Xtest.to_csv("Xtest.csv", index=False)
    ytrain.to_csv("ytrain.csv", index=False)
    ytest.to_csv("ytest.csv", index=False)

    print(f"\nTrain set: {Xtrain.shape[0]} rows | buyers: {ytrain.mean():.1%}")
    print(f"Test set : {Xtest.shape[0]} rows | buyers: {ytest.mean():.1%}")
    print("Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")


if __name__ == "__main__":
    main()

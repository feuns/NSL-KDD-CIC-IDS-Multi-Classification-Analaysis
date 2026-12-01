import glob
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split


# paths
_HERE        = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR    = os.path.join(_HERE, '..', 'data', 'cicids2017')
_CACHE_DIR   = os.path.join(_HERE, '..', 'cache')
_TRAIN_PATH  = os.path.join(_CACHE_DIR, 'cicids_train.parquet')
_TEST_PATH   = os.path.join(_CACHE_DIR, 'cicids_test.parquet')
_SCALER_PATH = os.path.join(_CACHE_DIR, 'cicids_scaler.pkl')

# label mapping
# map the granular cic ids labels -> coarse categories
LABEL_MAP = {
    'BENIGN'                         : 'Normal',
    # DoS fam
    'DoS Hulk'                       : 'DoS',
    'DoS GoldenEye'                  : 'DoS',
    'DoS slowloris'                  : 'DoS',
    'DoS Slowhttptest'               : 'DoS',
    'Heartbleed'                     : 'DoS',          # protocol-level DoS
    'DDoS'                           : 'DoS',
    # probe / scanning
    'PortScan'                       : 'PortScan',
    # brute force
    'FTP-Patator'                    : 'BruteForce',
    'SSH-Patator'                    : 'BruteForce',
    # web
    'Web Attack \x96 Brute Force'    : 'WebAttack',
    'Web Attack \x96 XSS'           : 'WebAttack',
    'Web Attack \x96 Sql Injection'  : 'WebAttack',
    'Web Attack Brute Force'       : 'WebAttack',
    'Web Attack XSS'               : 'WebAttack',
    'Web Attack Sql Injection'     : 'WebAttack',
    # botnet / infiltration
    'Bot'                            : 'Botnet',
    'Infiltration'                   : 'Botnet',
}

# paths
_DATA_DIR = "data/cicids2017"
OUTPUT_PFX = "CICIDS"

def load_datasets() -> pd.DataFrame:
    """Concatenate all day-CSVs and return a single raw DataFrame."""
    csv_files = sorted(glob.glob(os.path.join(_DATA_DIR, '*.csv')))
    if not csv_files:
        raise FileNotFoundError(
            f"no CSV files found in '{_DATA_DIR}'.\n"
            "Expected path: data/cicids2017/*.csv"
        )
    print(f"found {len(csv_files)} CSV files: loading...")
    frames = []
    for f in csv_files:
        print(f"  reading {os.path.basename(f)} ...", end=' ')
        df = pd.read_csv(f, low_memory=False)
        # strip leading/trailing whitespace from column names (known quirk)
        df.columns = df.columns.str.strip()
        print(f"{len(df):,} rows")
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    print(f"total rows after concat: {len(combined):,}")
    return combined


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """drop NaN/inf rows, strip labels, apply coarse mapping."""
    # replace inf with NaN then drop
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df)
    df.dropna(inplace=True)
    print(f"dropped {before - len(df):,} rows containing NaN/inf.")

    # normalise label column name
    if ' Label' in df.columns:
        df.rename(columns={' Label': 'Label'}, inplace=True)

    # strip whitespace from label strings - why does this even exist
    df['Label'] = df['Label'].str.strip()

    # apply coarse mapping -> unknown labels -> 'Other'
    #df['Label'] = df['Label'].apply(lambda x: LABEL_MAP.get(x, 'Other'))
    #print("Label distribution after mapping:")
    #print(df['Label'].value_counts())
    return df


def map_attack(df: pd.DataFrame) -> pd.DataFrame:
    # map granular labels -> coarse categories. Mirrors NSL-KDD map_attack()
    print("\n--- mapping attack categories ---")
    df["category"] = df["Label"].map(LABEL_MAP)
 
    unmapped = df[df["category"].isna()]["Label"].unique()
    if len(unmapped) > 0:
        print(f"warning: {len(unmapped)} unmapped label(s): {unmapped}")
        df["category"] = df["category"].fillna("unknown")
 
    # keep original label for parity with NSL-KDD parquet schema
    df.rename(columns={"Label": "label"}, inplace=True)
 
    print("\nclass distribution:")
    counts = df["category"].value_counts()
    total = len(df)
    for cat, count in counts.items():
        print(f"    {cat:<10} {count:>8,} ({count / total * 100:.1f}%)")
 
    return df
 
 
def make_train_test_split(df: pd.DataFrame):
    # stratified 80/20 split — CIC-IDS-2017 has no official partition
    print("\n--- stratified 80/20 train/test split ---")
    df_train, df_test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["category"]
    )
    df_train = df_train.reset_index(drop=True)
    df_test  = df_test.reset_index(drop=True)
    print(f"Train: {len(df_train):,}  Test: {len(df_test):,}")
    return df_train, df_test
 
 
def scale_num_columns(df_train: pd.DataFrame, df_test: pd.DataFrame):
    print("\n--- scaling numerical features ---")
    skip_cols = {"label", "category"}
    numerical_cols = [c for c in df_train.columns
                      if c not in skip_cols and df_train[c].dtype in [np.float64, np.float32, np.int64, np.int32]]
 
    print(f"scaling {len(numerical_cols)} numerical columns")
    scaler = StandardScaler()
    df_train[numerical_cols] = scaler.fit_transform(df_train[numerical_cols])
    df_test[numerical_cols]  = scaler.transform(df_test[numerical_cols])
    print("scaling complete: fitted on training set, applied to both")
    return df_train, df_test, scaler
 
 
def run_pca(df_train: pd.DataFrame, n_components=0.95):
    # PCA on training features: mirrors run_pca() from Preprocessing-GP.py.
    print("\n--- running PCA on training data ---")
    label_cols = ["label", "category"]
    X = df_train.drop(columns=label_cols)
    y = df_train[label_cols]
    print(f"feature matrix: {X.shape}, labels: {y.shape}")
 
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    print(f"PCA reduced shape: {X_pca.shape}")
    print(f"explained variance ratio sum: {pca.explained_variance_ratio_.sum():.4f}")
    return X_pca, y, pca
 
 
def save_compress(df_train, df_test, prefix: str):
    print("\n--- saving processed data ---")

    try:
        import pyarrow  # noqa
        train_path = f"{prefix}_train_processed.parquet"
        test_path  = f"{prefix}_test_processed.parquet"

        df_train.to_parquet(train_path, index=False)
        df_test.to_parquet(test_path, index=False)

    except ImportError:
        print("pyarrow not available → falling back to CSV")

        train_path = f"{prefix}_train_processed.csv"
        test_path  = f"{prefix}_test_processed.csv"

        df_train.to_csv(train_path, index=False)
        df_test.to_csv(test_path, index=False)

    print(f"saved: {train_path}")
    print(f"saved: {test_path}")
    return train_path, test_path
 
 
def save_pca_versions(X_pca, df_train: pd.DataFrame, output_prefix: str):
    pca_cols = [f"PC{i+1}" for i in range(X_pca.shape[1])]
    df_pca   = pd.DataFrame(X_pca, columns=pca_cols)
 
    df_A = pd.concat([df_pca, df_train["category"].reset_index(drop=True)], axis=1)
    df_A.to_parquet(f"{output_prefix}-PCA_A.parquet", index=False)
 
    df_B = pd.concat([df_pca,
                      df_train["label"].reset_index(drop=True),
                      df_train["category"].reset_index(drop=True)], axis=1)
    df_B.to_parquet(f"{output_prefix}-PCA_B.parquet", index=False)
 
    df_C = df_pca.copy()
    df_C.to_parquet(f"{output_prefix}-PCA_C.parquet", index=False)
 
    print("\nsaved PCA datasets:")
    print(f"{output_prefix}-PCA_A.parquet  (PCA + category)")
    print(f"{output_prefix}-PCA_B.parquet  (PCA + label + category)")
    print(f"{output_prefix}-PCA_C.parquet  (PCA only)")


def load_preprocessed_train():
    train_path = f"{OUTPUT_PFX}_train_processed.parquet"
    if not os.path.exists(train_path):
        print("cache not found — running preprocessing pipeline...")
        main()
    df = pd.read_parquet(train_path)
    feature_cols = [c for c in df.columns if c not in ("label", "category")]
    X = df[feature_cols].values.astype(np.float32)
    y = pd.Series(df["category"].values)
    return X, y, feature_cols


def load_preprocessed_test():
    test_path = f"{OUTPUT_PFX}_test_processed.parquet"
    if not os.path.exists(test_path):
        print("cache not found — running preprocessing pipeline...")
        main()
    df = pd.read_parquet(test_path)
    feature_cols = [c for c in df.columns if c not in ("label", "category")]
    X = df[feature_cols].values.astype(np.float32)
    y = pd.Series(df["category"].values)
    return X, y
 
 
def main():
    # load all day-CSVs
    df = load_datasets()
 
    # clean NaN/inf
    df = clean_data(df)
 
    # map labels -> coarse categories (Normal, DoS, Probe, R2L, U2R)
    df = map_attack(df)
 
    # stratified 80/20 split (no official partition unlike NSL-KDD)
    df_train, df_test = make_train_test_split(df)
 
    # scale numerical features
    df_train, df_test, scaler = scale_num_columns(df_train, df_test)
 
    # PCA + save PCA parquets
    X_pca, y, pca_model = run_pca(df_train)
    save_pca_versions(X_pca, df_train, OUTPUT_PFX)
 
    # save full processed train/test
    save_compress(df_train, df_test, OUTPUT_PFX)
 
 
if __name__ == "__main__":
    main()

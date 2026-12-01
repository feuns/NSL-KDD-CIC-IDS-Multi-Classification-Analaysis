#B00310314 - Ross Skalley - Network Intrusion Project - Pre-Processing
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

col_names = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]


attack_map = {
    # DoS - overwhelm the network until it shuts down
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "worm": "DoS",

    # Probe - scan and map network hosts/services
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",

    # R2L - unauthorised remote access to local machine
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L", "warezclient": "R2L",
    "warezmaster": "R2L", "sendmail": "R2L", "named": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "httptunnel": "R2L",

    # U2R - escalate from normal user to root access
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "mailbomb": "U2R", "ps": "U2R",
    "sqlattack": "U2R", "xterm": "U2R",

    # Normal traffic
    "normal": "Normal"
}

categorical_cols = ["protocol_type", "service", "flag"]

#Load the train and test Datasets

def Load_Datasets(file):
    print(f"\n---Loading {file} ---")

    df = pd.read_csv(
        file,
        header=None,
        names=col_names
    )

    print(f"\nLoaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
    df = df.drop(columns=["difficulty"]) #Column not necessary
    print(f"After dropping difficulty column: {df.shape[1]} columns")

    return df

def map_attack(df):
    print("\n --- Mapping attack categories ---")

    df["category"] = df["label"].map(attack_map)

    #check for anything that didn't map
    unmapped = df[df["category"].isna()]["label"].unique()
    if len(unmapped) > 0:
        print(f"WARNING: {len(unmapped)} unmapped attack types found: {unmapped}")
        df["category"] = df["category"].fillna("unknown")
    
    print("\nClass Distribution:")
    counts = df["category"].value_counts()
    total = len(df)
    for cat, count in counts.items():
        print(f"    {cat:<10} {count:>7,} ({count/total*100:.1f}%)")

    return df

def one_hot_encoding(df):
    print("\n---Applying One-Hot-Encoding to categorical columns ---")
    print(f"Columns before O.H.E: {df.shape[1]}")

    #Check unique values in each categorical column before encoding
    for col in categorical_cols:
        n_unique = df[col].nunique()
        print(f"    {col}: {n_unique} unique values")

    encoded_df = pd.get_dummies(
        df,
        columns=categorical_cols,
        drop_first=True,
        dtype=int
    )

    print(f"Columns after encoding: {encoded_df.shape[1]}")
    print(f"    (added {encoded_df.shape[1] - df.shape[1]} new columns)")  
    print(f"")  

    return encoded_df

def scale_num_columns(df_train, df_test):
    print("\n--- Scaling Numerical Features ---")
    #Scale all columns except label, category, and dummy columns
    label_cols = ["label", "category"]
    dummy_cols = [c for c in df_train.columns
                  if any(c.startswith(cat + "_") for cat in categorical_cols)]
    skip_cols = label_cols + dummy_cols

    numerical_cols = [c for c in df_train.columns if c not in skip_cols]
    print(f"Scaling {len(numerical_cols)} numerical columns")

    scaler = StandardScaler()

    #Fit on TRAINING DATA ONLY
    df_train[numerical_cols] = scaler.fit_transform(df_train[numerical_cols])
    
    #Apply same scaler to test data (without refitting)
    df_test[numerical_cols] = scaler.transform(df_test[numerical_cols])

    print("Scaling complete - fitted on training set, applied to both")

    return df_train, df_test, scaler

def align_columns(df_train, df_test):
    print("\n--- Aligning train/test columns ---")

    train_cols = set(df_train.columns)
    test_cols = set(df_test.columns)

    #Add any columns from the train set that are missing in the test set as zeros
    missing_in_test = train_cols - test_cols - {"label", "category"}
    if missing_in_test:
        print(f"Adding {len(missing_in_test)} missing columns to test set (zeros)")
        for col in missing_in_test:
            df_test[col] = 0
    
    #Drop any columns (from test) present in test but not train
    extra_in_test = test_cols - train_cols
    if extra_in_test:
        print(f"Dropping {len(extra_in_test)} extra columns from test")
        df_test = df_test.drop(columns=list(extra_in_test))

    #Re-order test columns to match train
    df_test = df_test[df_train.columns]

    print(f"Final aligned shape - Train: {df_train.shape}, Test: {df_test.shape}")

    return df_train, df_test

def run_pca(df_train, n_components = 0.95):
    print("n--- Running PCA on Training Data ---")

    label_cols = ["label", "category"]

    X = df_train.drop(columns=label_cols)
    y = df_train[label_cols]

    print(f"Feature Matrix:{X.shape}, Labels:{y.shape}")

    #Fit PCA to retain 95% variance

    pca = PCA(n_components = n_components)
    X_pca = pca.fit_transform(X)

    print(f"PCA reduced shape: {X_pca.shape}")
    print(f"Explained variance ratio sum: {pca.explained_variance_ratio_.sum():.4f}")

    return X_pca, y, pca

def save_compress(df_train, df_test):
    print("\n--- Saving processed data as parquet")

    train_path = "NSL-KDD_Train_Processed.parquet"
    test_path = "NSL-KDD_Test_Processed.parquet"

    df_train.to_parquet(train_path, index=False, compression="snappy")
    df_test.to_parquet(test_path, index=False, compression="snappy")

    print(f"Saved: {train_path}")
    print(f"Saved: {test_path}")

    return train_path, test_path

def save_pca_versions(X_pca, df_train, output_prefix = "NSL-KDD-PCA"):
    # Convert PCA matrix to DataFrame

    pca_cols = [f"PC{i+1}" for i in range(X_pca.shape[1])]
    df_pca = pd.DataFrame(X_pca, columns=pca_cols)

    # Option A: PCA + Category

    df_A = pd.concat([df_pca, df_train["category"]. reset_index(drop=True)], axis = 1)
    df_A.to_parquet(f"{output_prefix}_A.parquet", index=False)

    # Option B: PCA + label + category

    df_B = pd.concat([df_pca,
                      df_train["label"].reset_index(drop=True),
                      df_train["category"].reset_index(drop=True)], axis=1)
    df_B.to_parquet(f"{output_prefix}_B.parquet", index=False)

    # Option C: PCA Only

    df_C = df_pca.copy()
    df_C.to_parquet(f"{output_prefix}_C.parquet", index = False)

    print("\nSaved PCA datasets: ")
    print(f"    {output_prefix}_A.parquet   (PCA + category)")
    print(f"    {output_prefix}_B.parquet   (PCA + label + category)")
    print(f"    {output_prefix}_C.parquet   (PCA Only)")

def main():
    # Assign the Datasets
    df_train = Load_Datasets("data/NSLKDD/KDDTrain+.txt")
    df_test = Load_Datasets("data/NSLKDD/KDDTest+.txt")

    # Map attack names
    df_train = map_attack(df_train)
    df_test = map_attack(df_test)

    # One Hot Encode categorical columns
    df_train = one_hot_encoding(df_train)
    df_test = one_hot_encoding(df_test)

    # Align Columns
    df_train, df_test = align_columns(df_train, df_test)

    # Scale Numerical columns
    df_train, df_test, scaler = scale_num_columns(df_train, df_test)

    X_pca, y, pca_model = run_pca(df_train)
    save_pca_versions(X_pca, df_train)

    # Save Processed Files
    save_compress(df_train, df_test)

if __name__ == "__main__":
    main()
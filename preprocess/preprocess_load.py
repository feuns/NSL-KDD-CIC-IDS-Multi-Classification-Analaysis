import pandas as pd

def load_preprocessed_train():
    df = pd.read_parquet("NSL-KDD_Train_Processed.parquet")

    label_cols = ["category", "label"]

    # Keep only the ones that actually exist

    label_cols = [col for col in label_cols if col in df.columns]

    if len(label_cols) == 0:
        raise ValueError(f"No label columns found. Columns: {df.columns.tolist()}")
    
    if len(label_cols) > 1:
        print("Warning: Multiple label columns found. Using 'category' as y.")

    # Use 'category' as the true label if present

    y_col = "category" if "category" in df.columns else label_cols[0]

    X = df.drop(columns=label_cols)
    y = df[y_col]

    return X, y, X.columns.tolist()

def load_preprocessed_test():
    df = pd.read_parquet("NSL-KDD_Test_Processed.parquet")

    label_cols = ["category", "label"]
    label_cols = [col for col in label_cols if col in df.columns]

    if len(label_cols) == 0:
        raise ValueError(f"No label columns found. Columns: {df.columns.tolist()}")
    
    y_col = "category" if "category" in df.columns else label_cols[0]

    X = df.drop(columns =label_cols)
    y = df[y_col]

    return X, y
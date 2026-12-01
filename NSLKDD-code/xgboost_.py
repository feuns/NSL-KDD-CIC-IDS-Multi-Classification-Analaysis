import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))  # Add parent directory to system path
from preprocess.preprocess_load import load_preprocessed_train, load_preprocessed_test
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder, LabelBinarizer
from xgboost import XGBClassifier
from feature_importance import xgb_feature_importance, compare_rf_xgb_importance
import pandas as pd
import numpy as np
import joblib

rf_model = joblib.load("NSLKDD-code/random_forest.pkl")  # Load pre-trained Random Forest model

# ----------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------

X_train, y_train, feature_names = load_preprocessed_train()  # Load training data
X_test, y_test = load_preprocessed_test()  # Load testing data

print("Loaded Shapes:", X_train.shape, X_test.shape)  

# ----------------------------------------------------
# 2. ENCODE LABELS 
# ----------------------------------------------------

le = LabelEncoder()  # Initialize label encoder
le.fit(pd.concat([pd.Series(y_train), pd.Series(y_test)], axis=0))  # Fit encoder on combined train and test labels

y_train_enc = le.transform(y_train)  # Transform training labels to encoded format
y_test_enc  = le.transform(y_test)  # Transform testing labels to encoded format

print("Label Classes:", le.classes_) 

# ----------------------------------------------------
# 3. CLASS IMBALANCE VIA SAMPLE WEIGHTS
# ----------------------------------------------------

string_weights = {  # Define weights for each class to address class imbalance
    'Normal': 1.0,
    'DoS':    1.0,
    'Probe':  1.0,
    'R2L':    8.0,
    'U2R':    10.0,
}

encoded_weights = {  # Map class labels to their corresponding weights
    le.transform([cls])[0]: w
    for cls, w in string_weights.items()
    if cls in le.classes_
}

sample_weights = np.array([encoded_weights.get(label, 1.0) for label in y_train_enc])  # Create sample weights array

print("Encoded class weights:", encoded_weights)  

# ----------------------------------------------------
# 4. TRAIN XGBOOST
# ----------------------------------------------------

model = XGBClassifier(  # Initialize XGBoost classifier with specified parameters
    n_estimators  = 600,
    max_depth     = 12,
    learning_rate = 0.05,
    subsample     = 0.8,
    eval_metric   = 'mlogloss',
    random_state  = 42
)

model.fit(X_train, y_train_enc, sample_weight=sample_weights)  # Fit the model on training data with sample weights

# ----------------------------------------------------
# 5. EVALUATE
# ----------------------------------------------------

y_pred = model.predict(X_test)  # Make predictions on the test set

print("\nClassification Report:")
print(classification_report(y_test_enc, y_pred, target_names=le.classes_))  # Print classification report

print("\nConfusion Matrix:")
print(confusion_matrix(y_test_enc, y_pred))  

lb = LabelBinarizer()  # Initialize label binarizer
y_test_binarized = lb.fit_transform(y_test_enc)  # Binarize the test labels

try:
    y_proba = model.predict_proba(X_test)  # Get predicted probabilities for the test set
    roc = roc_auc_score(y_test_binarized, y_proba, multi_class="ovr")  # Calculate ROC-AUC score
    print("\nROC-AUC:", roc)  # Print ROC-AUC score
except Exception as e:
    print("\nROC-AUC: Not available —", e)  # Handle exceptions during ROC-AUC calculation

# ----------------------------------------------------
# 6. FEATURE IMPORTANCE
# ----------------------------------------------------

df_xgb_importance = xgb_feature_importance(  # Get feature importance from the XGBoost model
    model          = model,
    feature_names  = feature_names,
    top_n          = 20,
    importance_type= "gain",
    plot           = True
)

df_compare = compare_rf_xgb_importance(  # Compare feature importance between Random Forest and XGBoost
    rf_model      = rf_model,
    xgb_model     = model,
    feature_names = feature_names
)

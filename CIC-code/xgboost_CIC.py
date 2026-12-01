import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from preprocess.preprocesscic import load_preprocessed_train, load_preprocessed_test
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import LabelBinarizer
from xgboost import XGBClassifier
from feature_importance_CIC import xgb_feature_importance, compare_rf_xgb_importance
import pandas as pd
import joblib


rf_model = joblib.load("CIC-code/random_forest_cic.pkl")  # loading a pre-trained Random Forest model

# ----------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------

X_train, y_train, feature_names = load_preprocessed_train()  # loading preprocessed training data and feature names
X_test, y_test = load_preprocessed_test()  # loading preprocessed testing data

print("Loaded Shapes:", X_train.shape, X_test.shape) 
# ----------------------------------------------------
# 2. ENCODE LABELS (SAME AS RF - MUST MATCH!)
# ----------------------------------------------------

le = LabelEncoder()  # initializing the LabelEncoder
le.fit(pd.concat([y_train, y_test], axis=0))  # fitting the encoder on the combined training and testing labels

y_train = le.transform(y_train)  # transforming training labels to encoded format
y_test = le.transform(y_test)  # transforming testing labels to encoded format

print("Label Classes:", le.classes_) 

# ----------------------------------------------------
# 3. HANDLE CLASS IMBALANCE VIA SAMPLE WEIGHTS
# ----------------------------------------------------

string_weights = {  # defining weights for each class to handle class imbalance
    'Normal':     1.0,
    'DoS':        1.0,
    'PortScan':   1.0,
    'BruteForce': 5.0,
    'WebAttack':  8.0,
    'Botnet':     10.0,
}

# creating a dictionary to map encoded class labels to their respective weights
encoded_weights = {
    le.transform([cls])[0]: w
    for cls, w in string_weights.items()
    if cls in le.classes_  # ensuring only classes present in the encoder are included
}

# XGBoost uses sample_weight per instance not class_weight
# so map each training label to its weight
import numpy as np  # importing numpy for numerical operations
sample_weights = np.array([encoded_weights.get(label, 1.0) for label in y_train])  # creating an array of sample weights based on training labels

print("Encoded class weights:", encoded_weights)  # printing the encoded class weights

# ----------------------------------------------------
# 4. TRAIN XGBOOST
# ----------------------------------------------------

model = XGBClassifier(  # initializing the XGBoost classifier with specified parameters
    n_estimators = 100,  # number of trees in the ensemble
    max_depth = 6,  # maximum depth of each tree
    learning_rate = 0.1,  # step size shrinkage
    eval_metric = 'mlogloss',  # evaluation metric for multiclass classification
    random_state = 42  # seed for reproducibility
)

model.fit(X_train, y_train, sample_weight=sample_weights)  # fitting the model on training data with sample weights

# ----------------------------------------------------
# 5. EVALUATE
# ----------------------------------------------------

y_pred = model.predict(X_test)  #making predictions on the test set

print("\nClassification Report:") 
print(classification_report(y_test, y_pred, target_names=le.classes_)) 

print("\nConfusion Matrix:") 
print(confusion_matrix(y_test, y_pred)) 

# binarize the output
lb = LabelBinarizer()  # initializing the LabelBinarizer
y_test_binarized = lb.fit_transform(y_test)  # binarizing the test labels

# calculate ROC-AUC
try:
    y_proba = model.predict_proba(X_test)  # getting predicted probabilities for the test set
    roc = roc_auc_score(y_test_binarized, y_proba, multi_class="ovr")  # calculating ROC-AUC score
    print("\nROC_AUC:", roc) 
except Exception as e:  # handling exceptions during ROC-AUC calculation
    print("\nROC-AUC: Not available", str(e))

# ----------------------------------------------------
# 6. FEATURE IMPORTANCE
# ----------------------------------------------------

df_xgb_importance = xgb_feature_importance(  # getting feature importance from the XGBoost model
    model          = model,  # passing the trained model
    feature_names  = feature_names,  # passing the feature names
    top_n          = 20,  # number of top features to display
    importance_type= "gain",  # type of importance to calculate
    plot           = True  # flag to plot the importance
)

df_compare = compare_rf_xgb_importance(  # comparing feature importance between Random Forest and XGBoost
    rf_model      = rf_model,  # passing the Random Forest model
    xgb_model     = model,  # passing the XGBoost model
    feature_names = feature_names  # passing the feature names
)
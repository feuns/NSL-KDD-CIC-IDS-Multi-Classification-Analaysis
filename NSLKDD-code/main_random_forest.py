import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from preprocess.preprocess_load import load_preprocessed_train, load_preprocessed_test
from train_random_forest import train_random_forest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import pandas as pd

# ----------------------------------------------------
# 1, LOAD DATA
#-----------------------------------------------------

X_train, y_train, feature_names = load_preprocessed_train()
X_test, y_test = load_preprocessed_test()

print("Loaded Shapes:", X_train.shape, X_test.shape)

# ----------------------------------------------------
# 2, ENCODE LABELS (FIT ON ALL LABELS TO AVOID ERRORS)
#-----------------------------------------------------

le = LabelEncoder()
le.fit(pd.concat([y_train, y_test], axis=0))

y_train = le.transform(y_train)
y_test = le.transform(y_test)

print("Label Classes:", le.classes_)

# ----------------------------------------------------
# 3, DEFINE CLASS WEIGHTS (STRING)
#-----------------------------------------------------

string_weights = {
    'Normal': 1.0,
    'Dos': 1.0,
    'probe': 1.0,
    'R2L': 8.0,
    'U2R': 10.0
}

# CONVERT TO ENCODED WEIGHTS

encoded_weights = {
    le.transform([cls])[0]: w
    for cls, w in string_weights.items()
    if cls in le.classes_
}

print("Encoded class weights: ", encoded_weights)

# ----------------------------------------------------
# 4, TRAIN MODEL
#-----------------------------------------------------

model = train_random_forest(
    X_train, y_train, 
    use_smote=True,
    custom_class_weights=encoded_weights
)

# ----------------------------------------------------
# 5, EVALUATE
#-----------------------------------------------------

y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

print("\nConfusion Matrix: ")
print(confusion_matrix(y_test, y_pred))

# ROC AUC

try:
    y_proba = model.predict_proba(X_test)
    roc = roc_auc_score(y_test, y_proba, multi_class="ovr")
    print("\nROC_AUC: ", roc)
except:
    print("\nROC-AUC: Not available")
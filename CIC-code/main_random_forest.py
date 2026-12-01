from preprocess.preprocesscic import load_preprocessed_train, load_preprocessed_test
from train_random_forest_CIC import train_random_forest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import pandas as pd

# ----------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------

X_train, y_train, feature_names = load_preprocessed_train() # load the preprocessed training data and labels
X_test, y_test = load_preprocessed_test() # load the preprocessed test data and labels

print("Loaded Shapes:", X_train.shape, X_test.shape)

# ----------------------------------------------------
# 2. ENCODE LABELS (FIT ON ALL LABELS TO AVOID UNSEEN CLASS ERRORS)
# ----------------------------------------------------

le = LabelEncoder() # initialise the label encoder to convert string labels to integers
le.fit(pd.concat([pd.Series(y_train), pd.Series(y_test)], axis=0)) # fit the encoder on the combined training and test labels to avoid unseen class errors

# transform training and test labels into encoded format
y_train_enc = le.transform(y_train)
y_test_enc  = le.transform(y_test)

print("Label Classes:", le.classes_) # print after encoding for reference

# ----------------------------------------------------
# 3. CLASS WEIGHTS
#    CIC minority classes: Botnet is tiny, WebAttack is small
# ----------------------------------------------------

string_weights = { # class weights - to handle class imbalance in the dataset
    'Normal':     1.0,
    'DoS':        1.0,
    'PortScan':   1.0,
    'BruteForce': 5.0,
    'WebAttack':  8.0,
    'Botnet':     10.0,
}

# create a dictionary of encoded class weights based on the fitted label encoder
encoded_weights = {
    le.transform([cls])[0]: w
    for cls, w in string_weights.items()
    if cls in le.classes_
}

print("Encoded class weights:", encoded_weights) # print for verification

# ----------------------------------------------------
# 4. TRAIN MODEL  (no SMOTE for CIC)
# ----------------------------------------------------

model = train_random_forest( # train random forest model using training data and encoded labels
    X_train, y_train_enc, # features and encoded labels
    feature_names=feature_names, # feature names for model interpretability
    custom_class_weights=encoded_weights # pass the class weights to the model
)

# ----------------------------------------------------
# 5. EVALUATE
# ----------------------------------------------------

y_pred = model.predict(X_test) # predict the labels for the test dataset using the trained model

# classification report to evaluate model performance
print("\nClassification Report:")
print(classification_report(y_test_enc, y_pred, target_names=le.classes_))

# print the confusion matrix to visualise prediction results
print("\nConfusion Matrix:")
print(confusion_matrix(y_test_enc, y_pred))

# ROC-AUC
try: # predict probabilities for test dataset & calculate ROC-AUC score for classification (multi class)
    y_proba = model.predict_proba(X_test)
    roc = roc_auc_score(y_test_enc, y_proba, multi_class="ovr")
    print("\nROC-AUC:", roc)
except Exception as e: # handle exceptions if ROC AUC fails
    print("\nROC-AUC: Not available —", e)
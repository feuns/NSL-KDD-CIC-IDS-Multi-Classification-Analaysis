from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
from feature_importance import rf_feature_importance
import joblib

def train_random_forest(
        X_train, y_train,
        use_smote = True,
        custom_class_weights = None,
        random_state = 42
):
    # Apply SMOTE only to training data

    if use_smote:
        sm = SMOTE(random_state=random_state)
        X_train, y_train = sm.fit_resample(X_train, y_train)

    # Class weights

    if custom_class_weights is None:
        class_weight = "balanced"
    else:
        class_weight = custom_class_weights
    
    # Random Forest Model

    rf = RandomForestClassifier(
        n_estimators = 200,
        max_depth=20, 
        class_weight=class_weight,
        n_jobs=-1,
        random_state=random_state
    )

    rf.fit(X_train, y_train)

    joblib.dump(rf, "models/random_forest.pkl")

    rf_importances = rf_feature_importance(
        rf,
        X_train.columns,
        top_n=20,
        plot=True
    )

    print(rf_importances.head())

    return rf
    
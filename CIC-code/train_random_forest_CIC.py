from sklearn.ensemble import RandomForestClassifier 
from feature_importance_CIC import rf_feature_importance  
import joblib  
import os  
def train_random_forest(
        X_train,  # fature matrix for training
        y_train,  # encoded labels for training
        feature_names,  # list of feature names corresponding to the feature matrix
        custom_class_weights=None,  # optional custom class weights for handling class imbalance
        random_state=42  # seed for random number generation for reproducibility
):
    """
    Train a Random Forest classifier for CIC-IDS-2017.

    No SMOTE — the dataset is large enough that the minority classes
    (Botnet, WebAttack) are handled via class weights only.

    Parameters
    ----------
    X_train        : np.ndarray  — feature matrix (already scaled)
    y_train        : array-like  — encoded integer labels
    feature_names  : list[str]   — column names in the same order as X_train
    custom_class_weights : dict | None
                     Encoded {class_int: weight} dict.  Falls back to
                     "balanced" if None.
    random_state   : int
    """

    # ----------------------------------------------------------------
    # Class weights
    # ----------------------------------------------------------------
    if custom_class_weights is None:  # check if custom class weights are provided
        class_weight = "balanced"  # use balanced class weights if none are provided
    else:
        class_weight = custom_class_weights  # use the provided custom class weights

    # ----------------------------------------------------------------
    # Model
    # ----------------------------------------------------------------
    rf = RandomForestClassifier(
        n_estimators=200,  # number of trees in the forest
        max_depth=20,  # maximum depth of the trees
        class_weight=class_weight,  # class weights to handle imbalance
        n_jobs=-1,  # use all available cores for parallel processing
        random_state=random_state  # set random state for reproducibility
    )

    rf.fit(X_train, y_train)  # fit the model to the training data

    # ----------------------------------------------------------------
    # Persist
    # ----------------------------------------------------------------
    os.makedirs("models", exist_ok=True)  # create a directory for models if it doesn't exist
    joblib.dump(rf, "CIC-code/random_forest_cic.pkl")  # save the trained model to a file
    print("Model saved to CIC-code/random_forest_cic.pkl")

    # ----------------------------------------------------------------
    # Feature importance (uses names, not DataFrame columns)
    # ----------------------------------------------------------------
    rf_importances = rf_feature_importance(
        rf,  #trained Random Forest model
        feature_names,  #names of the features
        top_n=20,  # number of top features to retrieve
        plot=True  # whether to plot the feature importances
    )
    print(rf_importances.head())  #display the top feature importances

    return rf 

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import xgboost as xgb

def rf_feature_importance(model, feature_names, top_n=20, plot=True):
    """
    Compute and optionally plot Random Forest feature importance.

    Parameters
    ----------
    model : trained RandomForestClassifier
        The fitted Random Forest model.
    feature_names : list or Index
        Names of the features in the same order as the training data.
    top_n : int
        Number of top features to display.
    plot : bool
        Whether to show a bar plot of the top features.

    Returns
    -------
    DataFrame
        Sorted feature importance table.
    """
    importances = model.feature_importances_  # get feature importance scores from the model

    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)  # create a DataFrame and sort by importance

    if plot:
        plt.figure(figsize=(10, 6))
        sns.barplot(
            data=df.head(top_n),  # select top_n features for plotting
            x="importance",
            y="feature",
            palette="viridis"
        )
        plt.title(f"Random Forest Top {top_n} Feature Importances")  
        plt.tight_layout() 
        plt.show() 

    return df  # return the DataFrame containing feature importances

def xgb_feature_importance(model, feature_names, top_n=20, importance_type="gain", plot=True):
    
    booster = model.get_booster() if hasattr(model, "get_booster") else model  
    booster.feature_names = list(feature_names)  # assign feature names to the booster

    # Get RAW importance scores
    score_dict = booster.get_score(importance_type=importance_type)  # retrieve importance scores based on the specified type

    # Align scores with feature order
    importances = np.array([score_dict.get(f, 0) for f in feature_names])  # create an array of importances aligned with feature names

    df = (
        pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        })
        .sort_values("importance", ascending=False)  # sort the DataFrame by importance
        .reset_index(drop=True)  # reset index for the DataFrame
    )

    df["feature"] = df["feature"].astype(str)  # ensure feature names are strings

    if plot:
        plt.figure(figsize=(10, 6))  
        sns.barplot(
            data=df.head(top_n),  # select top_n features for plotting
            x="importance",
            y="feature",
            palette="magma"
        )
        plt.title(f"XGBoost Top {top_n} Feature Importances ({importance_type.capitalize()})")  # Set the title of the plot
        plt.tight_layout()  # adjust layout to prevent clipping of tick-labels
        plt.show()  

    return df  # return the DataFrame containing feature importances

def compare_rf_xgb_importance(rf_model, xgb_model, feature_names, top_n=20, importance_type="gain", plot=True):

    # Random Forest Importances 
    rf_importances = rf_model.feature_importances_  

    df_rf = (
        pd.DataFrame({
            "feature": feature_names,
            "rf_importance": rf_importances
        })
        .sort_values("rf_importance", ascending=False)  # sort the DataFrame by Random Forest importance
        .reset_index(drop=True)  # reset index for the DataFrame
    )

    # XGB Importances
    booster = xgb_model.get_booster() if hasattr(xgb_model, "get_booster") else xgb_model  # get the booster from the XGBoost model
    booster.feature_names = list(feature_names) 

    score_dict = booster.get_score(importance_type=importance_type)  # retrieve importance scores based on the specified type
    xgb_importances = np.array([score_dict.get(f, 0) for f in feature_names])  # create an array of importances aligned with feature names
    xgb_importances = xgb_importances / xgb_importances.sum()  # normalize the XGBoost importances

    df_xgb = (
        pd.DataFrame({
            "feature": feature_names,
            "xgb_importance": xgb_importances
        })
        .sort_values("xgb_importance", ascending=False)  # sort the DataFrame by XGBoost importance
        .reset_index(drop=True)
    )

    # Merge For Comparison
    df_merged = df_rf.merge(df_xgb, on="feature")  # merge Random Forest and XGBoost DataFrames for comparison

    # Plot
    if plot:
        plt.figure(figsize=(14, 8)) 

        # select top features by each model
        df_plot_rf = df_rf.head(top_n)  # select top_n features from Random Forest
        df_plot_xgb = df_xgb.head(top_n)  # select top_n features from XGBoost

        # convert feature names to string to avoid seaborn issues
        df_plot_rf["feature"] = df_plot_rf["feature"].astype(str)  # ensure feature names are strings
        df_plot_xgb["feature"] = df_plot_xgb["feature"].astype(str)  # ensure feature names are strings

        # subplot layout
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))  # create subplots for side-by-side comparison

        # RF Plot
        sns.barplot(
            data=df_plot_rf,
            x="rf_importance",
            y="feature",
            palette="viridis",
            ax=axes[0]  # assign to the first subplot
        )
        axes[0].set_title(f"Random Forest Top {top_n} Feature Importances")  # set the title for Random Forest plot

        # XGB Plot
        sns.barplot(
            data=df_plot_xgb,
            x="xgb_importance",
            y="feature",
            palette="magma",
            ax=axes[1]  # assign to the second subplot
        )
        axes[1].set_title(f"XGBoost Top {top_n} Feature Importances ({importance_type})") 

        plt.tight_layout()  
        plt.show() 

    return df_merged  

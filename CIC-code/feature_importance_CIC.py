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
    #extracting feature importance from the model
    importances = model.feature_importances_ 

    df = pd.DataFrame({
        "feature": feature_names, # creating a dataframe with feature names
        "importance": importances # adding corresponding importances
    }).sort_values("importance", ascending=False) #sort dataframe by importance 

    # check if the plot flag is set to True
    if plot:
        plt.figure(figsize=(10, 6)) # selecting the top_n features for plotting
        sns.barplot(
            data=df.head(top_n), # selecting the top_n features for plotting
            x="importance", 
            y="feature",
            palette="viridis" # choosing a colour palette for the plot
        )
        plt.title(f"Random Forest Top {top_n} Feature Importances")
        plt.tight_layout() # adjus the layout to prevent overlap
        plt.show()

    #returning the dataframe with feature importance
    return df

def xgb_feature_importance(model, feature_names, top_n=20, importance_type="gain", plot=True):
    
    booster = model.get_booster() if hasattr(model, "get_booster") else model # get booster from model
    booster.feature_names = list(feature_names) # assign feature names to booster

    # Get RAW importance scores
    score_dict = booster.get_score(importance_type=importance_type) # retrieve importance scores based on the specified type

    # Align scores with feature order
    importances = np.array([score_dict.get(f, 0) for f in feature_names]) # create an array of importance aligned with feature names

    df = (
        pd.DataFrame({
            "feature": feature_names, # create a dataframe with feature names
            "importance": importances # adding the correspoding importances
        })
        .sort_values("importance", ascending=False) # sorting the dataframe by importance
        .reset_index(drop=True) # resetting the index of the dataframe
    )

    #ensure feature names are strings
    df["feature"] = df["feature"].astype(str)

    if plot: # check if the plot flag is set to True
        plt.figure(figsize=(10, 6)) # set the figure size for the plot
        sns.barplot(
            data=df.head(top_n), # selecting the top_n features for plotting
            x="importance", 
            y="feature",
            palette="magma"
        )
        plt.title(f"XGBoost Top {top_n} Feature Importances ({importance_type.capitalize()})")
        plt.tight_layout()
        plt.show()

    return df

def compare_rf_xgb_importance(rf_model, xgb_model, feature_names, top_n=20, importance_type="gain", plot=True):

    # Random Forest Importances 
    rf_importances = rf_model.feature_importances_ # extracting feature importances from the Random Forest model

    df_rf = (
        pd.DataFrame({
            "feature": feature_names, # create dataframe with feature names
            "rf_importance": rf_importances # add corresponding RF importances
        })
        .sort_values("rf_importance", ascending=False) # sort values by RF importance
        .reset_index(drop=True) # reset index of dataframe
    )

    # XGB Importances
    booster = xgb_model.get_booster() if hasattr(xgb_model, "get_booster") else xgb_model # get the booster from the XGBoost model
    booster.feature_names = list(feature_names) # assign feature names to booster

    score_dict = booster.get_score(importance_type=importance_type) # retrieving importance scores based on the specified type
    xgb_importances = np.array([score_dict.get(f, 0) for f in feature_names]) # creating an array of importances aligned with feature names
    xgb_importances = xgb_importances / xgb_importances.sum() # normalising the XGBoost importances

    df_xgb = (
        pd.DataFrame({
            "feature": feature_names,
            "xgb_importance": xgb_importances # add corresponding xgboost importances
        })
        .sort_values("xgb_importance", ascending=False) # sort dataframe by xgboost importance 
        .reset_index(drop=True) # reset the index of dataframe
    )

    # Merge For Comparison
    df_merged = df_rf.merge(df_xgb, on="feature") # merging the two dataframes on feature names for comparison

    # Plot
    if plot: # check if the plot flag is set to true
        plt.figure(figsize=(14, 8)) # setting the figure size for the plot

        # Select top features by each model
        df_plot_rf = df_rf.head(top_n) # select the top_n features from RF dataframe
        df_plot_xgb = df_xgb.head(top_n) # select the top_n features from XGBoost dataframe

        # Convert feature names to string to avoid seaborn issues
        df_plot_rf["feature"] = df_plot_rf["feature"].astype(str)
        df_plot_xgb["feature"] = df_plot_xgb["feature"].astype(str)

        # Subplot layout
        fig, axes = plt.subplots(1, 2, figsize=(16, 8)) # create subplot for side-by-side comparison

        # RF Plot
        sns.barplot(
            data=df_plot_rf, # using RF DF for plotting
            x = "rf_importance", #x axis
            y = "feature", # y axis
            palette="viridis", # colour palette
            ax=axes[0] #specify first subplot
        )
        axes[0].set_title(f"Random Forest Top {top_n} Feature Importances") # title

        # XGB Plot
        sns.barplot(
            data=df_plot_xgb,
            x="xgb_importance",
            y = "feature",
            palette="magma",
            ax=axes[1] # specify second subplot
        )
        axes[1].set_title(f"XGBoost Top {top_n} Feature Importances ({importance_type})")

        plt.tight_layout()
        plt.show()

    return df_merged
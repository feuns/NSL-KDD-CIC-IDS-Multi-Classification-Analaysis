# Network Intrusion Detection - NSL-KDD & CIC-IDS-2017

## Project Structure
project/
├── preprocess/
│   ├── __init__.py
│   ├── preprocess_code.py       # NSL-KDD preprocessing pipeline
│   ├── preprocess_load.py       # NSL-KDD train/test loaders
│   └── preprocesscic.py         # CIC-IDS-2017 preprocessing pipeline + loaders
├── NSLKDD-code/
│   ├── main_random_forest.py
│   ├── train_random_forest.py
│   ├── xgboost.py
│   ├── feature_importance.py
│   ├── PCA_Analysis.py
│   ├── kmeans_on_PCA.py
│   ├── pam_clustering.py
│   ├── run_pam.py
│   ├── tsne.py
│   └── random_forest.pkl         # saved NSL RF model
├── CIC-code/
│   ├── main_random_forest.py
│   ├── train_random_forest_CIC.py
│   ├── xgboost_CIC.py
│   ├── feature_importance_CIC.py
│   ├── PCA_Analysis_CIC.py
│   ├── kmeans_on_PCA_CIC.py
│   ├── pam_clustering_CIC.py
│   ├── run_pam_CIC.py
│   ├── tsne_CIC.py
│   └── random_forest_cic.pkl 
├── data/
│   ├── NSLKDD/
│   │   ├── KDDTrain+.txt
│   │   └── KDDTest+.txt
│   └── cicids2017/
│       └── *.csv


## Dataset Setup
NSL-KDD: KDDTrain.txt+ & KDDTest+.txt are located in data/NSLKDD
CIC-IDS-2017: Download the day-CSVs from: https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset
**Please place CIC CSVs in data/cicids2017/**

## Run Order

### NSL-KDD
1. python preprocess/preprocess_code.py        # generates NSL-KDD_Train/Test_Processed.parquet + PCA parquets
2. python NSLKDD-code/PCA_Analysis.py
3. python NSLKDD-code/kmeans_on_PCA.py
4. python NSLKDD-code/run_pam.py               # slow - 2000pt stratified sample, ~10-20 min
5. python NSLKDD-code/main_random_forest.py    # generates random_forest.pkl
6. python NSLKDD-code/xgboost.py               # requires random_forest.pkl for comparison plot
7. python NSLKDD-code/tsne.py                  # generates tsne plot separately

### CIC-IDS-2017
1. python preprocess/preprocesscic.py          # generates CICIDS_train/test_processed.parquet + PCA parquets
2. python CIC-code/PCA_Analysis_CIC.py
3. python CIC-code/kmeans_on_PCA_CIC.py
4. python CIC-code/run_pam_CIC.py              # slow - same 2000pt cap
5. python CIC-code/main_random_forest.py       # generates models/random_forest_cic.pkl
6. python CIC-code/xgboost_CIC.py
7. python CIC-code/tsne.py

## Important Notes
- All scripts must be run from the project ROOT directory, not from inside the subfolder.
  Correct:   python NSLKDD-code/xgboost.py
  Wrong:     cd NSLKDD-code && python xgboost.py   <-- breaks preprocess imports
- The preprocess/ folder must contain __init__.py for package imports to work.
- CIC preprocessing auto-runs if cached parquets are missing.
- PAM uses a hard cap of 2000 stratified points - this is intentional for speed.
- When K-Means was run on laptop it returned a memory error. Could not replicate error on another machine. 

## Dependencies
pip install scikit-learn xgboost imbalanced-learn kmedoids pyarrow pandas numpy matplotlib seaborn joblib fastparquet

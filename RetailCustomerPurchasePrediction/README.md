Retail Customer Purchase Prediction
===================================

Predict whether an online session will result in a purchase using the UCI “Online Shoppers Purchasing Intention” dataset. This repo includes:

- A Jupyter notebook for end‑to‑end EDA, feature engineering, modeling and evaluation
- A Streamlit app (`app.py`) to interactively explore predictions
- A saved model/pipeline artifact under `models/`


Project structure
-----------------

```
.
├── app.py                          # Streamlit app entry point
├── RetailCustomerPurchasePrediction.ipynb   # EDA + modeling notebook
├── online_shoppers_intention.csv   # Dataset (UCI)
├── models/
│   └── rf_pipeline.joblib          # Trained sklearn Pipeline
├── images/
│   └── feature_importance_ranked.png  # Saved feature-importance chart
└── pages/
		└── 1_Graphs.py                 # Streamlit page with charts
```


Dataset
-------

UCI Online Shoppers Purchasing Intention dataset. Each row is a user session; the target is whether the session resulted in a purchase (`Revenue`).


Features (everything in “feature”)
----------------------------------

Below is a concise overview of the features used in the model and how they’re handled. Numeric features are scaled; categoricals are one‑hot encoded. Class imbalance is addressed with SMOTE during training.

- Numeric features (scaled with StandardScaler)
	- `Administrative`
	- `Administrative_Duration`
	- `Informational`
	- `Informational_Duration`
	- `ProductRelated`
	- `ProductRelated_Duration`
	- `BounceRates`
	- `ExitRates`
	- `PageValues`
	- `SpecialDay`

- Categorical features (one‑hot encoded)
	- `Month`
	- `OperatingSystems`
	- `Browser`
	- `Region`
	- `TrafficType`
	- `VisitorType` (e.g., Returning_Visitor, New_Visitor, Other)
	- `Weekend` (True/False)

- Target
	- `Revenue` (True/False)


Modeling at a glance
--------------------

- Preprocessing with `sklearn.compose.ColumnTransformer`:
	- Numeric: Standard scaling
	- Categorical: One‑hot encoding
- Sampling: `imblearn.over_sampling.SMOTE` on the training set
- Classifier: Random Forest (`sklearn.ensemble.RandomForestClassifier`) wrapped in a `sklearn.pipeline.Pipeline`
- Persisted artifact: `models/rf_pipeline.joblib`


Feature importance
------------------

The model’s feature importances (from the fitted tree‑based classifier) are saved and visualized as a ranked horizontal bar chart:

![Feature Importance](images/feature_importance_ranked.png)

This plot is produced directly from the trained pipeline by reading `feature_importances_` and matching them to the transformed feature names from the preprocessor. If you retrain the model, rerun the notebook cell that generates this image to refresh it.


How to run
----------

1) Environment setup

```bash
# Optional but recommended
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install streamlit scikit-learn pandas numpy seaborn matplotlib imbalanced-learn joblib
```

2) Run the Streamlit app

```bash
streamlit run app.py
```

3) Work with the notebook

Open `RetailCustomerPurchasePrediction.ipynb` and execute cells in order. The notebook performs:

- EDA and data cleaning
- Train/validation split
- Preprocessing + SMOTE + model training
- Evaluation and feature-importance visualization (saves to `images/feature_importance_ranked.png`)


Reproducibility notes
---------------------

- Random seeds are set where practical (e.g., in SMOTE and classifiers), but exact results can vary across platforms and library versions.
- If you update scikit‑learn or imbalanced‑learn, re‑run the notebook to refresh the trained pipeline and images.


References
----------

- UCI Machine Learning Repository: Online Shoppers Purchasing Intention Dataset
	https://archive.ics.uci.edu/ml/datasets/online+shoppers+purchasing+intention+dataset


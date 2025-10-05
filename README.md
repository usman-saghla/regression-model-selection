# Model Selection — Regression Experiments

This repo contains a set of regression experiments (notebooks) used to compare different regression algorithms on the same dataset. The goal was to explore model performance and selection techniques across classical supervised regression methods.

## Contents

- `Data.csv` — dataset used for all notebooks. Columns: AT, V, AP, RH, PE (features -> target). PE is the target variable (power output).
- `multiple_linear_regression.ipynb` — baseline linear regression model.
- `polynomial_regression.ipynb` — polynomial features + linear regression to model non-linear relationships.
- `decision_tree_regression.ipynb` — decision tree regressor.
- `random_forest_regression.ipynb` — ensemble method (Random Forest) regression.
- `support_vector_regression.ipynb` — SVR with feature scaling.

## Quick Summary of Models and Key Implementation Notes

- Multiple Linear Regression
  - Uses `sklearn.linear_model.LinearRegression`.
  - Good baseline for linear relationships.

- Polynomial Regression
  - Uses `sklearn.preprocessing.PolynomialFeatures` (degree 4 in the notebook) then `LinearRegression` on transformed features.
  - Beware of high-degree polynomial overfitting when features are many or dataset is large.

- Decision Tree Regression
  - Uses `sklearn.tree.DecisionTreeRegressor`.
  - Interpretable but may overfit; try `max_depth` / pruning for generalization.

- Random Forest Regression
  - Uses `sklearn.ensemble.RandomForestRegressor` (n_estimators=10 in the notebook).
  - Robust ensemble; good default when decision trees overfit.

- Support Vector Regression (SVR)
  - Uses `sklearn.svm.SVR` with `rbf` kernel and explicit feature scaling (`StandardScaler`).
  - Scale features (X and y) before training and invert transform on predictions.

## Dataset

The dataset `Data.csv` contains meteorological/power plant related features and the target column `PE` (power output). Notebooks load the CSV via `pandas.read_csv('Data.csv')` and split into `X` (all columns except last) and `y` (last column).

Note: The attached `Data.csv` is the single source of truth used by all notebooks.

## How to run

Prerequisites

- Python 3.8+ (3.10 or later recommended)
- Install dependencies (see `requirements.txt`)

Install dependencies (PowerShell):

```powershell
python -m pip install --upgrade pip; python -m pip install -r .\requirements.txt
```

Open and run notebooks

1. Start Jupyter (optional):

```powershell
jupyter notebook
```

2. Open any notebook in this `Regression` folder and run cells top to bottom. Each notebook is self-contained: it loads `Data.csv`, splits into train/test sets, fits the model, prints predictions vs. ground truth, and computes an R^2 score (via `sklearn.metrics.r2_score`).

Tips

- For SVR: make sure scaling is applied exactly as in the notebook to both training and test sets.
- For polynomial regression: the notebook uses degree=4. If you change degree or add polynomial features, watch out for exploding feature counts and consider regularization.

## Reproducing common checks

- Print predictions vs. ground truth: notebooks use

  ```python
  np.set_printoptions(precision=2)
  print(np.concatenate((y_pred.reshape(len(y_pred),1), y_test.reshape(len(y_test),1)),1))
  ```

- Compute R^2 (already in each notebook):

  ```python
  from sklearn.metrics import r2_score
  r2_score(y_test, y_pred)
  ```

## Suggested next steps / experiments

- Hyperparameter tuning: grid search or randomized search (`GridSearchCV` / `RandomizedSearchCV`) for Random Forest, SVR, Decision Tree.
- Cross-validation: replace single train/test split with K-Fold CV to get more robust performance estimates.
- Regularization: try Ridge/Lasso for polynomial regression to reduce overfitting.
- Feature engineering: scale features consistently; evaluate feature importances from tree-based models.

## Notes & assumptions

- The notebooks assume `Data.csv` is in the same folder. If you move files, update the relative paths.
- Notebooks use scikit-learn for modeling and metrics, NumPy/pandas for data handling, and Matplotlib for plotting where present.

## Files added by this README (for convenience)

- `requirements.txt` — lists Python package dependencies used across the notebooks.



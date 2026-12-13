import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import add_features

RANDOM_STATE = 42

# 1) Load + clean (raw columns only; encoding/scaling happen inside the pipeline)
df = pd.read_csv("insurance.csv").drop_duplicates().reset_index(drop=True)
X = df.drop(columns="charges")
y = df["charges"]

# 2) Split FIRST, so nothing from the test set leaks into preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=X["smoker"]
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")


# 3) Preprocessing pipeline (fit on train only)
def make_pipeline(model):
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), ["age", "bmi", "children", "obese", "smoker_obese"]),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), ["sex", "smoker", "region"]),
        ]
    )
    return Pipeline(
        [("features", FunctionTransformer(add_features)), ("prep", pre), ("model", model)]
    )


candidates = {
    "Linear Regression": make_pipeline(LinearRegression()),
    "Random Forest": make_pipeline(
        RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE)
    ),
    "Gradient Boosting": make_pipeline(GradientBoostingRegressor(random_state=RANDOM_STATE)),
}

# 4) Compare models with 5-fold CV on the training set
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = {}
for name, pipe in candidates.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
    cv_scores[name] = scores.mean()
    print(f"{name:20s} CV R2 = {scores.mean():.3f} (+/- {scores.std():.3f})")

# 5) Tune the best tree-based model a little
grid = GridSearchCV(
    make_pipeline(GradientBoostingRegressor(random_state=RANDOM_STATE)),
    param_grid={
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [2, 3, 4],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.8, 1.0],
    },
    cv=cv,
    scoring="r2",
    n_jobs=-1,
)
grid.fit(X_train, y_train)
print("Best params:", grid.best_params_, f"| tuned CV R2 = {grid.best_score_:.3f}")
best = grid.best_estimator_

# 6) Final, honest evaluation on the untouched test set
def evaluate(model, name):
    pred = model.predict(X_test)
    return {
        "model": name,
        "r2": round(r2_score(y_test, pred), 4),
        "mae": round(mean_absolute_error(y_test, pred), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
    }

baseline = candidates["Linear Regression"].fit(X_train, y_train)
results = [evaluate(baseline, "Linear Regression (baseline)"), evaluate(best, "Tuned Gradient Boosting")]
for r in results:
    print(r)

# 7) Save model + metrics for the app
joblib.dump(best, "model.pkl")
with open("metrics.json", "w") as f:
    json.dump(
        {
            "results": results,
            "cv_r2_tuned": round(grid.best_score_, 4),
            "best_params": grid.best_params_,
            "n_train": len(X_train),
            "n_test": len(X_test),
        },
        f,
        indent=2,
    )
print("Saved model.pkl and metrics.json")

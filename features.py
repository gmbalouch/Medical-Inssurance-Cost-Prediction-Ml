"""Feature engineering shared by training and the Streamlit app.

Kept in its own module so the saved model (model.pkl) can be loaded
anywhere that has this file next to it.
"""
import pandas as pd

OBESE_BMI = 30  # WHO threshold


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["obese"] = (X["bmi"] >= OBESE_BMI).astype(int)
    X["smoker_obese"] = X["obese"] * (X["smoker"] == "yes").astype(int)
    return X


def fit_final_model(csv_path="insurance.csv", best_params=None, random_state=42):
    """Rebuild the final model from the CSV (same split/params as train_model.py).

    Used by the app as a fallback when model.pkl can't be loaded, e.g. because
    the deployed scikit-learn version differs from the one that saved it.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

    df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)
    X, y = df.drop(columns="charges"), df["charges"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=X["smoker"]
    )
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), ["age", "bmi", "children", "obese", "smoker_obese"]),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), ["sex", "smoker", "region"]),
        ]
    )
    pipe = Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("prep", pre),
            ("model", GradientBoostingRegressor(random_state=random_state)),
        ]
    )
    if best_params:
        pipe.set_params(**best_params)
    return pipe.fit(X_train, y_train)
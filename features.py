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

import json

import joblib
import pandas as pd
import streamlit as st

import features  # needed to unpickle add_features and for the fallback rebuild

st.set_page_config(page_title="Insurance Cost Predictor", page_icon="🩺", layout="centered")


@st.cache_data
def load_metrics():
    with open("metrics.json") as f:
        return json.load(f)


metrics = load_metrics()


@st.cache_resource
def load_model():
    # Use the saved model if it loads; otherwise rebuild it from the CSV
    # (handles scikit-learn version differences between training and deployment).
    try:
        return joblib.load("model.pkl")
    except Exception:
        return features.fit_final_model("insurance.csv", metrics.get("best_params"))


model = load_model()
final = metrics["results"][-1]

st.title("🩺 Medical Insurance Cost Predictor")
st.caption(
    "Estimates yearly medical insurance charges (USD) from personal and lifestyle factors. "
    "Trained on the public Kaggle insurance dataset (1,337 records)."
)

with st.sidebar:
    st.header("Your details")
    age = st.slider("Age", 18, 64, 30)
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
    height_cm = st.number_input("Height (cm)", 120.0, 220.0, 170.0, step=1.0)
    weight_kg = st.number_input("Weight (kg)", 30.0, 200.0, 70.0, step=1.0)
    children = st.slider("Children covered", 0, 5, 0)
    smoker = st.radio("Smoker", ["no", "yes"], horizontal=True)
    region = st.selectbox("Region (US)", ["northeast", "northwest", "southeast", "southwest"])

bmi = weight_kg / (height_cm / 100) ** 2
if bmi < 18.5:
    bmi_label = "Underweight"
elif bmi < 25:
    bmi_label = "Normal"
elif bmi < 30:
    bmi_label = "Overweight"
else:
    bmi_label = "Obese"

col1, col2 = st.columns(2)
col1.metric("Your BMI", f"{bmi:.1f}")
col2.metric("Category", bmi_label)

if st.button("Predict insurance cost", type="primary", use_container_width=True):
    row = pd.DataFrame(
        [{"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}]
    )
    pred = max(float(model.predict(row)[0]), 0.0)
    mae = final["mae"]
    st.success(f"### Estimated yearly charges: ${pred:,.0f}")
    st.caption(f"Typical error on unseen data is about ±${mae:,.0f} (mean absolute error).")

    # What-if: same person, opposite smoking status
    other = row.copy()
    other["smoker"] = "no" if smoker == "yes" else "yes"
    other_pred = max(float(model.predict(other)[0]), 0.0)
    label = "non-smoker" if smoker == "yes" else "smoker"
    st.info(f"Same profile as a **{label}**: ${other_pred:,.0f} (difference ${abs(pred - other_pred):,.0f})")

st.divider()
st.subheader("Model performance")
c1, c2, c3 = st.columns(3)
c1.metric("R² (test set)", f"{final['r2']:.2f}")
c2.metric("MAE", f"${final['mae']:,.0f}")
c3.metric("RMSE", f"${final['rmse']:,.0f}")
st.caption(
    f"5-fold cross-validated R²: {metrics['cv_r2_tuned']:.2f} • "
    f"Trained on {metrics['n_train']} rows, tested on {metrics['n_test']} unseen rows."
)
with st.expander("About this model"):
    st.markdown(
        "- Pipeline: feature engineering → scaling/one-hot encoding → tuned Gradient Boosting\n"
        "- Engineered features: obesity flag (BMI ≥ 30) and smoker × obese interaction\n"
        "- Educational demo only. Not a real insurance quote."
    )
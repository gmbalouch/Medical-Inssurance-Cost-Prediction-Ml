# 🩺 Medical Insurance Cost Predictor

An end-to-end machine learning project that estimates yearly medical insurance charges (USD) from a person's age, sex, BMI, number of children, smoking status and region, deployed as an interactive Streamlit web app.

**🔗 Live demo:** YOUR_STREAMLIT_APP_LINK
**📓 Notebook (EDA & preprocessing):** YOUR_COLAB_OR_GITHUB_NOTEBOOK_LINK

![App screenshot](screenshot.jpeg)

---

## Problem

Insurers price policies using personal and lifestyle risk factors. The goal is to predict an individual's yearly medical charges (a **regression** problem) and understand which factors drive cost the most.

## Dataset

- Public [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) (Kaggle)
- 1,338 records, reduced to 1,337 after removing 1 duplicate row
- Features: `age`, `sex`, `bmi`, `children`, `smoker`, `region` → target: `charges`
- No missing values

## Approach

1. **EDA:** distributions, outliers (boxplots), category counts and a correlation heatmap. Smoking status and age showed the strongest relationship with charges.
2. **Feature engineering:** an obesity flag (BMI ≥ 30) and a **smoker × obese interaction** feature, since the combination of smoking and obesity drives the highest charges.
3. **Train/test split first:** 80/20 stratified on `smoker`, so no information from the test set leaks into preprocessing.
4. **Single scikit-learn `Pipeline`:** feature engineering → `StandardScaler` (numeric) + `OneHotEncoder` (categorical) → model. The deployed app feeds raw user inputs into the same pipeline used in training.
5. **Model comparison:** Linear Regression, Random Forest and Gradient Boosting compared with 5-fold cross-validation on the training set.
6. **Hyperparameter tuning:** `GridSearchCV` on Gradient Boosting (learning rate, depth, number of trees, subsample).
7. **Final evaluation** on the held-out test set, which was never used for tuning.

## Results

| Model | R² (test) | MAE | RMSE |
|---|---|---|---|
| Linear Regression (baseline) | 0.918 | $2,140 | $3,440 |
| **Tuned Gradient Boosting** | **0.919** | **$2,170** | **$3,429** |

- **5-fold cross-validated R² (tuned model): 0.843**
- Best parameters: `learning_rate=0.03`, `max_depth=2`, `n_estimators=200`, `subsample=0.8`
- Trained on 1,069 rows, tested on 268 unseen rows

**How to read this:** the model explains roughly 84–92% of the variation in charges, and its predictions are off by about $2,100–$2,200 on average. The cross-validated score (0.84) is the more conservative estimate; the test score (0.92) reflects one particular split.

### Key findings

- **Smoking status is the dominant cost driver.** In the app, the same profile as a smoker versus a non-smoker differs by many thousands of dollars.
- **The engineered smoker × obese interaction feature did most of the work.** A regularised linear model with this feature performs almost as well as tuned Gradient Boosting, so on a small tabular dataset like this, good features mattered more than model complexity.

## Run it locally

```bash
git clone YOUR_REPO_URL
cd YOUR_REPO_NAME
pip install -r requirements.txt

# (optional) retrain the model: regenerates model.pkl and metrics.json
python train_model.py

streamlit run app.py
```

## Project structure

```
├── app.py            # Streamlit web app
├── train_model.py    # split, model comparison, tuning, evaluation, saving
├── features.py       # shared feature engineering (used by training and the app)
├── insurance.csv     # dataset
├── model.pkl         # trained pipeline
├── metrics.json      # evaluation metrics shown in the app
└── requirements.txt
```

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib / Seaborn · Streamlit

## Limitations

- Small dataset (1,337 rows) from a single source, with US regions only; it may not generalise to other countries or healthcare systems.
- Charges are modelled as-is (no log transform); errors are larger for very high-cost cases.
- This is an educational project. **It is not a real insurance quote or medical advice.**

## Possible improvements

- Log-transform the target or try quantile regression to better handle expensive outliers
- Add SHAP explanations to show why each prediction was made
- Add prediction intervals instead of a single point estimate

## Author

**Ghulam Mustafa**: Software Engineering student, Mehran University of Engineering and Technology
GitHub: https://github.com/gmbalouch  

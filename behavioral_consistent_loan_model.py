
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.feature_selection import mutual_info_regression

# ------------------- Load & Prepare Data ------------------- #
df = pd.read_csv("loan_cleaned_day2.csv")

# Drop leakage and high-cardinality columns
leakage_cols = ['installment', 'funded_amnt', 'funded_amnt_inv']
df.drop(columns=[col for col in leakage_cols if col in df.columns], inplace=True)

# Drop rows with missing values in core features
df = df[['annual_inc', 'dti', 'home_ownership', 'term', 'purpose', 'loan_amnt']].dropna()

# Clip unrealistic DTI and income values
df['dti'] = df['dti'].clip(upper=50)
df['annual_inc'] = df['annual_inc'].clip(upper=df['annual_inc'].quantile(0.99))

# Encode categorical variables
df = pd.get_dummies(df, columns=['home_ownership', 'term', 'purpose'], drop_first=True)

# ------------------- Mutual Information (optional) ------------------- #
X = df.drop(columns='loan_amnt')
y = df['loan_amnt']
mi_scores = mutual_info_regression(X, y)
important_features = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)
print("\n🔍 Top features by mutual information:")
print(important_features.head(10))

# ------------------- Define Monotonic Constraints ------------------- #
mono_constraints = []
for col in X.columns:
    if col == 'annual_inc':
        mono_constraints.append(1)
    elif col == 'dti':
        mono_constraints.append(-1)
    else:
        mono_constraints.append(0)

# ------------------- Train-Test Split ------------------- #
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ------------------- Train XGBoost Regressor ------------------- #
xgb_model = XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    monotone_constraints=mono_constraints,
    verbosity=1
)
xgb_model.fit(X_train, y_train)

# ------------------- Evaluation ------------------- #
y_pred = xgb_model.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)

print(f"✅ R² Score: {r2:.4f}")
print(f"📉 RMSE: {rmse:.2f}")

# ------------------- Save Model and Features ------------------- #
joblib.dump(xgb_model, "xgb_loan_model.pkl")
joblib.dump(X.columns.tolist(), "model_features.pkl")
print("✅ Model and features saved for Streamlit.")

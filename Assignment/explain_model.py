import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Load data and model
df = pd.read_csv("cleaned_cars_data.csv")
model = joblib.load("car_price_model.joblib")

# Get features (same as during training)
X = df.drop(columns=['price', 'location'])
y = df['price']

# Split to get a sample for SHAP (using random_state 42 for consistency)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# SHAP needs the processed features
# We can use the preprocessor from the model pipeline
preprocessor = model.named_steps['preprocessor']
X_test_transformed = preprocessor.transform(X_test)

# Get feature names after transformation
# numerical columns are first, followed by categorical OHE
numerical_cols = ['year', 'mileage', 'engine_capacity']
cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(['make', 'model', 'fuel_type', 'color', 'condition'])
feature_names = np.concatenate([numerical_cols, cat_feature_names])

# Create SHAP Explainer
# XGBoost models can use TreeExplainer for efficiency
# We use the model part of the pipeline
xgb_model = model.named_steps['model']
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test_transformed)

# Visualization 1: Summary Plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_transformed, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png")
print("SHAP summary plot saved as 'shap_summary.png'")

# Visualization 2: Feature Importance Bar Plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_transformed, feature_names=feature_names, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("shap_importance.png")
print("SHAP feature importance plot saved as 'shap_importance.png'")

# Visualization 3: Predicted vs Actual
y_pred = model.predict(X_test)
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.savefig("actual_vs_predicted.png")
print("Actual vs Predicted plot saved as 'actual_vs_predicted.png'")

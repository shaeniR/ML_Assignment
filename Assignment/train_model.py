import pandas as pd
import numpy as np
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load cleaned data
df = pd.read_csv("cleaned_cars_data.csv")

# Define features and target
X = df.drop(columns=['price', 'location']) # Location might be too high cardinality for a simple model
y = df['price']

# Identify categorical and numerical columns
categorical_cols = ['make', 'model', 'fuel_type', 'color', 'condition']
numerical_cols = ['year', 'mileage', 'engine_capacity']

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

# Define the model pipeline
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', XGBRegressor(objective='reg:squarederror', random_state=42))
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Hyperparameter tuning
param_dist = {
    'model__n_estimators': [100, 200, 500],
    'model__max_depth': [3, 5, 7, 10],
    'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
    'model__subsample': [0.7, 0.8, 0.9],
    'model__colsample_bytree': [0.7, 0.8, 0.9]
}

print("Starting RandomizedSearchCV...")
search = RandomizedSearchCV(pipeline, param_distributions=param_dist, n_iter=10, cv=3, scoring='r2', verbose=1, random_state=42)
search.fit(X_train, y_train)

best_model = search.best_estimator_
print(f"Best parameters: {search.best_params_}")

# Evaluate
y_pred = best_model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\nModel Evaluation:")
print(f"R2 Score: {r2:.4f}")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

# Save the model
joblib.dump(best_model, "car_price_model.joblib")
print("\nModel saved to 'car_price_model.joblib'")

# Save evaluation results
with open("evaluation.txt", "w") as f:
    f.write(f"R2 Score: {r2:.4f}\n")
    f.write(f"MAE: {mae:.2f}\n")
    f.write(f"RMSE: {rmse:.2f}\n")
    f.write(f"Best Params: {search.best_params_}\n")

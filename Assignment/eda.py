import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load dataset
file_path = "patpat_cars_dataset_with_price - patpat_cars_dataset_with_price.csv.csv"
df = pd.read_csv(file_path)

print("Initial data info:")
print(df.info())

# 1. Clean price column
def clean_price(price_str):
    if pd.isna(price_str) or price_str == "N/A":
        return np.nan
    try:
        # Remove "Rs:", spaces, and commas
        cleaned = price_str.replace("Rs:", "").replace(",", "").strip()
        return float(cleaned)
    except Exception as e:
        print(f"Error cleaning price '{price_str}': {e}")
        return np.nan

df['price'] = df['price'].apply(clean_price)

# 2. Clean mileage column
def clean_mileage(mileage_val):
    if pd.isna(mileage_val) or mileage_val == "N/A":
        return np.nan
    if isinstance(mileage_val, str):
        try:
            cleaned = mileage_val.replace(",", "").strip()
            return float(cleaned)
        except:
            return np.nan
    return float(mileage_val)

df['mileage'] = df['mileage'].apply(clean_mileage)

# 3. Clean engine_capacity
def clean_engine(engine_val):
    if pd.isna(engine_val) or engine_val == 0:
        return np.nan
    return float(engine_val)

df['engine_capacity'] = df['engine_capacity'].apply(clean_engine)

# Drop rows where price is missing (this is our target)
df = df.dropna(subset=['price'])

print("\nData after cleaning target and key columns:")
print(df.describe())

# Save cleaned data for training
df.to_csv("cleaned_cars_data.csv", index=False)
print("\nCleaned data saved to 'cleaned_cars_data.csv'")

# EDA Plots
plt.figure(figsize=(10, 6))
sns.histplot(df['price'], kde=True)
plt.title("Distribution of Car Prices")
plt.savefig("price_dist.png")

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='year', y='price', alpha=0.5)
plt.title("Price vs Year")
plt.savefig("price_vs_year.png")

plt.figure(figsize=(12, 8))
top_makes = df['make'].value_counts().nlargest(10).index
sns.boxplot(data=df[df['make'].isin(top_makes)], x='make', y='price')
plt.xticks(rotation=45)
plt.title("Price Distribution by Top 10 Makes")
plt.savefig("price_by_make.png")

print("\nEDA plots saved: price_dist.png, price_vs_year.png, price_by_make.png")

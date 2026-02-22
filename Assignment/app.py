import streamlit as st
import pandas as pd
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt

# Load model and data (for options)
model = joblib.load("car_price_model.joblib")
df = pd.read_csv("cleaned_cars_data.csv")

st.set_page_config(page_title="Sri Lanka Car Price Predictor", layout="wide")

st.title("🚗 Sri Lanka Car Price Predictor")
st.markdown("""
Predict the price of a car based on its features. This model was trained on recent Sri Lankan marketplace data.
""")

# Sidebar for inputs
st.sidebar.header("Car Specifications")

make = st.sidebar.selectbox("Make", sorted(df['make'].unique()))
# Filter models based on make
models_for_make = sorted(df[df['make'] == make]['model'].unique())
model_name = st.sidebar.selectbox("Model", models_for_make)

year = st.sidebar.number_input("Year", min_value=1950, max_value=2026, value=2015)
mileage = st.sidebar.number_input("Mileage (km)", min_value=0, max_value=1000000, value=50000)
engine_capacity = st.sidebar.number_input("Engine Capacity (cc)", min_value=0, max_value=10000, value=1500)

fuel_type = st.sidebar.selectbox("Fuel Type", sorted(df['fuel_type'].unique()))
condition = st.sidebar.selectbox("Condition", sorted(df['condition'].unique()))
color = st.sidebar.selectbox("Color", sorted(df['color'].unique()))

# Predict Button
if st.sidebar.button("Predict Price"):
    # Prepare input data
    input_data = pd.DataFrame({
        'make': [make],
        'model': [model_name],
        'year': [year],
        'mileage': [mileage],
        'engine_capacity': [engine_capacity],
        'fuel_type': [fuel_type],
        'color': [color],
        'condition': [condition]
    })

    # Prediction
    prediction = model.predict(input_data)[0]
    st.success(f"### Estimated Price: Rs. {prediction:,.2f}")

    # Parallel Display: Details and Explainability
    st.divider()
    res_col_left, res_col_right = st.columns([1, 2])

    with res_col_left:
        st.subheader("📋 Vehicle Details")
        # Custom CSS for transparent box
        st.markdown(
            """
            <style>
            .details-box {
                background-color: rgba(255, 255, 255, 0.05);
                border-radius: 10px;
                padding: 20px;
                border: 1px solid rgba(255, 255, 255, 0.1);
                backdrop-filter: blur(10px);
            }
            </style>
            """,
            unsafe_allow_html=True
        )
        
        with st.container():
            st.markdown(f"""
            <div class="details-box">
                <p><strong>Make:</strong> {make}</p>
                <p><strong>Model:</strong> {model_name}</p>
                <p><strong>Year:</strong> {year}</p>
                <p><strong>Mileage:</strong> {mileage:,} km</p>
                <p><strong>Engine:</strong> {engine_capacity} cc</p>
                <p><strong>Fuel:</strong> {fuel_type}</p>
                <p><strong>Condition:</strong> {condition}</p>
                <p><strong>Color:</strong> {color}</p>
            </div>
            """, unsafe_allow_html=True)

    with res_col_right:
        st.subheader("🔍 Why this price?")
        
        # Apply SHAP
        preprocessor = model.named_steps['preprocessor']
        xgb_model = model.named_steps['model']
        
        input_transformed = preprocessor.transform(input_data)
        if hasattr(input_transformed, "toarray"):
            input_transformed_dense = input_transformed.toarray()
        else:
            input_transformed_dense = input_transformed
            
        explainer = shap.TreeExplainer(xgb_model)
        shap_val = explainer.shap_values(input_transformed_dense)
        
        # Feature names
        numerical_cols = ['year', 'mileage', 'engine_capacity']
        cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(['make', 'model', 'fuel_type', 'color', 'condition'])
        feature_names = np.concatenate([numerical_cols, cat_feature_names])
        
        # SHAP TreeExplainer might return single value or list depending on version/XGBoost
        s_val = shap_val[0] if isinstance(shap_val, (list, np.ndarray)) and len(shap_val.shape) > 1 else shap_val
        if len(s_val.shape) > 1: s_val = s_val[0]

        # # --- Enhanced "Why this price?" Section ---
        # st.markdown("### 📊 Why this price?")
        
        
        # 1. Prepare Data and Mapping
        base_price = explainer.expected_value
        impacts = s_val.flatten()
        rows = []
        
        # Helper for Feature Mapping
        def get_feature_info(name, idx):
            if name == 'year': 
                return 'Year', str(year), f"{2026-year} years newer than average" if year > 2010 else "Standard age depreciation"
            elif name == 'mileage': 
                return 'Mileage', f"{mileage:,} km", "Low mileage for age adds value" if mileage < 50000 else "High mileage usage"
            elif name == 'engine_capacity': 
                return 'Engine', f"{engine_capacity} cc", "Powerful engine premium" if engine_capacity > 2000 else "Standard engine efficiency"
            
            # Map categorical features: make_Toyota -> (Make, Toyota)
            for cat in ['make', 'model', 'fuel_type', 'color', 'condition']:
                if name.startswith(cat + '_'):
                    val = name.replace(cat + '_', '')
                    if input_transformed_dense[0][idx] == 1:
                        impact = impacts[idx]
                        expl = "Market demand factor"
                        if cat == 'make': expl = "European premium brand" if val in ['Alfa Romeo', 'BMW', 'Mercedes Benz'] else "Standard brand value"
                        elif cat == 'condition': expl = "Brand new cars have highest premium" if val == 'Brand New' else "Used vehicle market rate"
                        elif cat == 'fuel_type': expl = "Diesel cars have higher resale value" if val == 'Diesel' else "Petrol configuration value"
                        elif cat == 'model': expl = "Premium model value" if impact >= 0 else "Standard model adjustment"
                        
                        return cat.capitalize().replace('_', ' '), val, expl
            return None, None, None

        # Build Table Rows
        for i, name in enumerate(feature_names):
            f_cat, f_val, f_expl = get_feature_info(name, i)
            if f_cat:
                rows.append({
                    'Feature': f_cat,
                    'Value': f_val,
                    'Impact': impacts[i],
                    'Explanation': f_expl if impacts[i] >= 0 else f_expl.replace("premium", "reduction").replace("adds value", "reduces value").replace("premium brand", "standard brand")
                })

        # Calculate "Other factors" (Location & everything else)
        accounted_impact = sum(r['Impact'] for r in rows)
        other_impact = prediction - (base_price + accounted_impact)
        rows.append({
            'Feature': 'Location / Other',
            'Value': '(from training)',
            'Impact': other_impact,
            'Explanation': "Location-based and minor adjustments"
        })

        df_breakdown = pd.DataFrame(rows)
        
        # 2. Display 4-Column Table
        df_display = df_breakdown.copy()
        df_display['Impact on Price'] = df_display['Impact'].apply(lambda x: f"{'+' if x>=0 else '-'} Rs. {abs(x):,.0f}")
        st.table(df_display[['Feature', 'Value', 'Impact on Price', 'Explanation']])



        # 4. Custom Visualization (Blue/Red Bar Chart)
        st.markdown("#### 📈 Impact Visualization")
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Sort for chart
        chart_df = df_breakdown.sort_values(by='Impact')
        # User requested Blue for positive, Red for negative
        colors = ['#ff4b4b' if x < 0 else '#1f77b4' for x in chart_df['Impact']]
        
        bars = ax.barh(chart_df['Feature'], chart_df['Impact'], color=colors)
        ax.set_xlabel('Impact on Price (Rs.)')
        ax.axvline(0, color='black', linewidth=0.8)
        
        # Add labels on bars
        for bar in bars:
            width = bar.get_width()
            label_x = width + (prediction/50 if width >= 0 else -prediction/50)
            ax.text(label_x, bar.get_y() + bar.get_height()/2, 
                    f"{'+' if width>=0 else '-'}Rs.{abs(width)/1e6:.2f}M", 
                    va='center', ha='left' if width >= 0 else 'right', 
                    fontsize=9, fontweight='bold')

        plt.tight_layout()
        st.pyplot(fig)

       
    
else:
    st.info("Adjust the car specifications in the sidebar and click **Predict Price**.")

# EDA section
with st.expander("Show Dataset Insights"):
    col1, col2 = st.columns(2)
    with col1:
        st.image("price_dist.png", caption="Price Distribution")
    with col2:
        st.image("price_vs_year.png", caption="Price Trends Over Time")
    st.image("shap_importance.png", caption="Global Feature Importance")

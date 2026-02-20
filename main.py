import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

# Professional UI Configuration
st.set_page_config(page_title="Biometric Manager", layout="wide")

st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #3B82F6; font-weight: 800; margin-bottom: 0px; }
    .sub-text { font-size: 1.1rem; font-weight: 500; margin-bottom: 20px; opacity: 0.8; }
    [data-testid="stMetricValue"] { font-size: 24px; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# BIOMETRIC MODEL MANAGER (STANDALONE)
# ==========================================

st.markdown("<div class='main-header'>Biometric Data Manager</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-text'>Upload new datasets, retrain the prediction model, and forecast operational needs.</div>", unsafe_allow_html=True)

# --- Configuration ---
MASTER_DATA_PATH = 'Dataset_Cleaned.csv'
DISTRICT_FILE_PATH = 'districts.txt'
MODEL_PATH = 'biometric_model_v1.pkl'

# --- Helper: Load Artifacts ---
def load_artifacts():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            st.error(f"Error loading model: {e}")
    return None

# --- Tabs ---
tab_m1, tab_m2 = st.tabs(["🔄 Update & Retrain", "🔮 Predict Outcomes"])

# --- TAB 1: UPLOAD & RETRAIN ---
with tab_m1:
    st.subheader("Upload Monthly Data")
    
    has_modules = False
    try:
        import data_cleanning as dc
        import train_model as tm
        has_modules = True
    except ImportError:
        st.error("⚠️ Modules `data_cleanning.py` and `train_model.py` are missing in the directory.")

    uploaded_file = st.file_uploader("Upload Monthly Dataset (CSV)", type=["csv"])
    
    if uploaded_file is not None and has_modules:
        try:
            new_data = pd.read_csv(uploaded_file)
            st.write("**Data Preview:**")
            st.dataframe(new_data.head())
            
            if st.button("Validate, Merge & Retrain", type="primary"):
                st.info("Running validation checks...")
                try:
                    # 1. Validation
                    dc.inspect_nulls(new_data)
                    dc.check_placeholders(new_data)
                    dc.check_numeric_logic(new_data)
                    
                    if os.path.exists(DISTRICT_FILE_PATH):
                        dc.validate_districts(new_data, DISTRICT_FILE_PATH)
                    else:
                        st.warning(f"⚠️ {DISTRICT_FILE_PATH} not found. Skipping district validation.")

                    st.success("✅ Validation Passed!")

                    # 2. Merge Data
                    with st.spinner("Merging with master dataset..."):
                        if os.path.exists(MASTER_DATA_PATH):
                            master_df = pd.read_csv(MASTER_DATA_PATH)
                            updated_df = pd.concat([master_df, new_data], ignore_index=True)
                        else:
                            updated_df = new_data
                        
                        updated_df.to_csv(MASTER_DATA_PATH, index=False)
                        st.write(f"Master dataset updated. Total rows: {len(updated_df)}")

                    # 3. Retrain Model
                    with st.spinner("Retraining model..."):
                        tm.train_and_save_model(MASTER_DATA_PATH, MODEL_PATH)
                        st.success("✅ Model Retrained & Saved Successfully!")

                except Exception as e:
                    st.error(f"Process Error: {e}")

        except Exception as e:
            st.error(f"Could not read uploaded file: {e}")

# --- TAB 2: PREDICTION ---
with tab_m2:
    st.subheader("Predict Biometric Data")
    
    artifacts = load_artifacts()
    
    if artifacts is None:
        st.warning("⚠️ No model found. Please train the model in the 'Update & Retrain' tab first.")
    else:
        model = artifacts.get('model')
        le_state = artifacts.get('le_state')
        le_district = artifacts.get('le_district')
        
        if os.path.exists(MASTER_DATA_PATH):
            df_master = pd.read_csv(MASTER_DATA_PATH)
            state_options = sorted(df_master['state'].astype(str).unique())
        else:
            df_master = pd.DataFrame()
            state_options = sorted(le_state.classes_)

        with st.container():
            col1, col2 = st.columns(2)
            
            with col1:
                pred_state = st.selectbox("State", state_options)
                
                if not df_master.empty and 'state' in df_master.columns:
                    districts_for_state = df_master[df_master['state'] == pred_state]['district']
                    district_options = sorted(districts_for_state.unique())
                else:
                    district_options = sorted(le_district.classes_)
                
                pred_district = st.selectbox("District", district_options)
                
            with col2:
                pred_year = st.number_input("Year", min_value=2000, max_value=2030, value=2026)
                month_map = {
                    "March": 3, "April": 4, "May": 5, "June": 6, 
                    "July": 7, "September": 9, "October": 10, "November": 11, "December": 12
                }
                pred_month_name = st.selectbox("Month", list(month_map.keys()))
                pred_month_num = month_map[pred_month_name]

            if st.button("Generate Prediction", type="primary"):
                try:
                    if pred_state not in le_state.classes_ or pred_district not in le_district.classes_:
                        st.error("Selected State/District was not in the training set.")
                    else:
                        state_enc = le_state.transform([pred_state])[0]
                        district_enc = le_district.transform([pred_district])[0]
                        
                        features = pd.DataFrame(
                            [[state_enc, district_enc, pred_year, pred_month_num]], 
                            columns=['state_encoded', 'district_encoded', 'year', 'month']
                        )
                        
                        prediction = model.predict(features)
                        res_5_17 = max(0, prediction[0][0])
                        res_17_plus = max(0, prediction[0][1])
                        
                        st.markdown("---")
                        st.subheader(f"Forecast: {pred_month_name} {pred_year}")
                        
                        mc1, mc2 = st.columns(2)
                        mc1.metric("Predicted Bio Age 5-17", f"{res_5_17:.0f}")
                        mc2.metric("Predicted Bio Age 17+", f"{res_17_plus:.0f}")
                        
                except Exception as e:
                    st.error(f"Prediction Error: {e}")

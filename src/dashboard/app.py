import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

# Configuration
API_URL = "http://localhost:5001"

st.set_page_config(page_title="NeuroTrace", layout="wide", page_icon="🧠")

# --- Custom CSS ---
st.markdown("""
<style>
    .main {
        background-color: #f5f7f9;
        color: #1e1e1e;
    }
    .stButton>button {
        color: white;
        background-color: #4CAF50;
        border-radius: 5px;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box_shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.title("🧠 NeuroTrace: Predictive Neurological Health")
st.markdown("**AI-Driven Clinical Decision Support System**")
st.markdown("---")

# --- Sidebar: Patient Input ---
with st.sidebar:
    st.header("Patient Data")
    
    # Static Data
    st.subheader("Demographics & Baseline")
    age = st.slider("Age", 40, 90, 65)
    gender = st.selectbox("Gender", ["Male", "Female"])
    family_history = st.checkbox("Family History of Neurological Disorders")
    baseline_updrs = st.slider("Baseline UPDRS Score", 0, 100, 10)
    baseline_mmse = st.slider("Baseline MMSE Score", 0, 30, 28)
    
    # Temporal Data Construction (Simplified for Demo)
    st.subheader("Visit History (Last 12 Months)")
    num_visits = st.slider("Number of Visits", 3, 10, 4)
    
    temporal_data = []
    
    # Let's simulate a progression trend based on a single "Current Status" input to make UI usable
    st.markdown("### Current Clinical Status")
    current_tremor = st.slider("Current Tremor", 0, 40, 5)
    current_rigidity = st.slider("Current Rigidity", 0, 40, 5)
    current_brady = st.slider("Current Bradykinesia", 0, 40, 5)
    current_cognitive = st.slider("Current Cognitive Score (MMSE)", 0, 30, 25)
    
    # Generate history by back-projecting (Linear interpolation from baseline to current)
    for i in range(num_visits):
        # i=0 is oldest, i=num_visits-1 is current
        ratio = i / (num_visits - 1) if num_visits > 1 else 1.0
        
        visit_dict = {
            'VisitMonth': i * 3,
            'Tremor': baseline_updrs * 0.5 + (current_tremor - baseline_updrs * 0.5) * ratio,
            'Rigidity': baseline_updrs * 0.4 + (current_rigidity - baseline_updrs * 0.4) * ratio,
            'Bradykinesia': baseline_updrs * 0.4 + (current_brady - baseline_updrs * 0.4) * ratio,
            'CognitiveScore': baseline_mmse + (current_cognitive - baseline_mmse) * ratio
        }
        temporal_data.append(visit_dict)
    
    predict_btn = st.button("Analyze Risk")

# --- Main Content ---

col1, col2 = st.columns([2, 1])

if predict_btn:
    # Prepare Payload
    payload = {
        'static': {
            'Age': age,
            'Gender': 1 if gender == "Male" else 0,
            'FamilyHistory': 1 if family_history else 0,
            'BaselineUPDRS': baseline_updrs,
            'BaselineMMSE': baseline_mmse,
        },
        'temporal': temporal_data
    }
    
    with st.spinner("Analyzing Patient Data..."):
        try:
            # 1. Get Prediction
            response = requests.post(f"{API_URL}/predict", json=payload)
            if response.status_code == 200:
                result = response.json()
                risk_score = result['risk_score_baseline'] # Use baseline for consistency with SHAP
                risk_score_trans = result['risk_score_transformer']
                
                # --- Display Risk ---
                with col1:
                    st.subheader("Risk Assessment")
                    
                    fig_gauge = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = risk_score * 100,
                        title = {'text': "Neurological Disorder Risk (%)"},
                        gauge = {
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 30], 'color': "lightgreen"},
                                {'range': [30, 70], 'color': "yellow"},
                                {'range': [70, 100], 'color': "salmon"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 50
                            }
                        }
                    ))
                    st.plotly_chart(fig_gauge, use_container_width=True)
                    
                    st.info(f"Transformer Model Score: {risk_score_trans*100:.1f}% | Ensemble Score: {result['risk_score_ensemble']*100:.1f}%")

                # --- Explainability ---
                with col2:
                    st.subheader("AI Explainability (SHAP)")
                    # 2. Get Explanation
                    exp_response = requests.post(f"{API_URL}/explain", json=payload)
                    if exp_response.status_code == 200:
                        exp_data = exp_response.json()
                        shap_values = exp_data['shap_values']
                        
                        # Plot
                        df_shap = pd.DataFrame(shap_values)
                        # Top 10 features
                        df_shap = df_shap.head(10)
                        
                        fig_shap = px.bar(
                            df_shap, 
                            x='shap_value', 
                            y='feature', 
                            orientation='h',
                            title="Top Risk Contributors",
                            color='shap_value',
                            color_continuous_scale=['green', 'red']
                        )
                        st.plotly_chart(fig_shap, use_container_width=True)
                        
                        st.markdown("**Interpretation:**")
                        st.markdown("- **Red bars (Right)** increase risk.")
                        st.markdown("- **Green bars (Left)** decrease risk.")
                    else:
                        st.error("Failed to get explanation.")
                
                # --- Continual Learning Simulation ---
                st.markdown("---")
                st.subheader("Continual Learning")
                if st.button("Submit Verified Outcome to Knowledge Base"):
                    update_response = requests.post(f"{API_URL}/update_model", json={})
                    if update_response.status_code == 200:
                        st.success("Data successfully added to replay buffer. Model update scheduled.")
                    else:
                        st.error("Failed to submit data.")

            else:
                st.error(f"Error: {response.text}")
        except Exception as e:
            st.error(f"Connection Error: {e}. Is the backend running?")
else:
    with col1:
        st.info("Adjust patient parameters in the sidebar and click 'Analyze Risk' to see results.")

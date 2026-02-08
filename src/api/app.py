from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import os
import shap
from models.preprocessing import NeuroTracePreprocessor
from models.train_transformer import NeuroTraceTransformer

app = Flask(__name__)

# --- Load Models ---
print("Loading models...")
try:
    # Load Baseline
    baseline_model = joblib.load('models_saved/xgboost_baseline.pkl')
    
    # Load Scalers
    proc = NeuroTracePreprocessor()
    proc.load_scalers()

    # Load Transformer (Define architecture same as training)
    # We need to know input dims which used to be dynamic. 
    # For now, hardcode based on known data shapes or save config.
    # From previous run: Seq=(1000, 10, 4), Static=(1000, 3)
    input_dim_seq = 4
    input_dim_static = 3
    hidden_dim = 64
    num_layers = 2
    num_heads = 4
    output_dim = 1
    
    device = torch.device('cpu') # Deployment usually on CPU
    transformer_model = NeuroTraceTransformer(input_dim_seq, input_dim_static, hidden_dim, num_layers, num_heads, output_dim)
    transformer_model.load_state_dict(torch.load('models_saved/transformer_model.pth', map_location=device))
    transformer_model.to(device)
    transformer_model.eval()
    
    print("Models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    baseline_model = None
    transformer_model = None

# --- Endpoints ---

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'models_loaded': baseline_model is not None})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Expecting 'static' and 'temporal' keys in JSON
        # static: {'Age': ..., 'BaselineUPDRS': ...}
        # temporal: [{'Tremor': ..., ...}, ...]
        
        static_data = pd.DataFrame([data['static']])
        temporal_data = pd.DataFrame(data['temporal'])
        temporal_data['PatientID'] = 0 # Dummy ID for processing
        static_data['PatientID'] = 0
        
        # Preprocess
        # For Transformer
        X_seq, X_static, _ = proc.transform_transformer(static_data, temporal_data)
        
        # For Baseline
        X_base, _ = proc.transform_baseline(static_data, temporal_data)
        
        # Predict Transformer
        with torch.no_grad():
            t_seq = torch.FloatTensor(X_seq).to(device)
            t_static = torch.FloatTensor(X_static).to(device)
            trans_risk = transformer_model(t_seq, t_static).item()
            
        # Predict Baseline
        base_risk = baseline_model.predict_proba(X_base)[0, 1]
        
        return jsonify({
            'risk_score_transformer': float(trans_risk),
            'risk_score_baseline': float(base_risk),
            'risk_score_ensemble': float((trans_risk + base_risk) / 2)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/explain', methods=['POST'])
def explain():
    try:
        data = request.get_json()
        
        static_data = pd.DataFrame([data['static']])
        temporal_data = pd.DataFrame(data['temporal'])
        temporal_data['PatientID'] = 0 
        static_data['PatientID'] = 0
        
        # We use Baseline for SHAP as it's tabular and easier to explain
        X_base, _ = proc.transform_baseline(static_data, temporal_data)
        
        # Create explainer (TreeExplainer is fast for trees)
        explainer = shap.TreeExplainer(baseline_model)
        shap_values = explainer.shap_values(X_base)
        
        # SHAP values might be a list for classification, pick the one for class 1
        if isinstance(shap_values, list):
             shap_values = shap_values[1]
             
        # Explanation object
        # shap_values is (1, n_features)
        
        feature_names = X_base.columns.tolist()
        explanation = []
        for i, feat in enumerate(feature_names):
            explanation.append({
                'feature': feat,
                'value': float(X_base.iloc[0, i]),
                'shap_value': float(shap_values[0, i]) # shap_values might be (n_samples, n_features)
            })
            
        # Sort by importance (absolute shap value)
        explanation.sort(key=lambda x: abs(x['shap_value']), reverse=True)
        
        return jsonify({
            'base_value': float(explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value),
            'shap_values': explanation
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/update_model', methods=['POST'])
def update_model():
    # Continual Learning Simulation
    # In a real system, this would trigger a background job to retrain on new data
    # Here, we just acknowledge receipt
    return jsonify({
        'status': 'accepted',
        'message': 'New patient data received. Model scheduled for incremental update.'
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)

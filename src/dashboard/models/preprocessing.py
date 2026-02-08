import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib
import os

class NeuroTracePreprocessor:
    def __init__(self):
        self.scaler_static = StandardScaler()
        self.scaler_temporal = MinMaxScaler()
        self.max_seq_len = 10 # Fixed sequence length for Transformer

    def fit(self, df_static, df_temporal):
        # Fit scalers on training data
        static_features = ['Age', 'BaselineUPDRS', 'BaselineMMSE']
        temporal_features = ['Tremor', 'Rigidity', 'Bradykinesia', 'CognitiveScore']

        self.scaler_static.fit(df_static[static_features])
        self.scaler_temporal.fit(df_temporal[temporal_features])
        
        # Save scalers
        os.makedirs('models_saved', exist_ok=True)
        joblib.dump(self.scaler_static, 'models_saved/scaler_static.pkl')
        joblib.dump(self.scaler_temporal, 'models_saved/scaler_temporal.pkl')

    def load_scalers(self):
        self.scaler_static = joblib.load('models_saved/scaler_static.pkl')
        self.scaler_temporal = joblib.load('models_saved/scaler_temporal.pkl')

    def transform_transformer(self, df_static, df_temporal):
        # Prepare data for PyTorch Transformer (NumPatients, SeqLen, Features)
        
        static_features = ['Age', 'BaselineUPDRS', 'BaselineMMSE']
        temporal_features = ['Tremor', 'Rigidity', 'Bradykinesia', 'CognitiveScore']
        
        # Merge static info to patients
        patient_ids = df_static['PatientID'].unique()
        X_seq = []
        X_static = []
        y = []

        # Normalize
        df_static_norm = df_static.copy()
        df_static_norm[static_features] = self.scaler_static.transform(df_static[static_features])
        
        df_temporal_norm = df_temporal.copy()
        df_temporal_norm[temporal_features] = self.scaler_temporal.transform(df_temporal[temporal_features])

        for pid in patient_ids:
            patient_visits = df_temporal_norm[df_temporal_norm['PatientID'] == pid].sort_values('VisitMonth')
            
            # Pad or truncate sequences
            visits_data = patient_visits[temporal_features].values
            if len(visits_data) > self.max_seq_len:
                visits_data = visits_data[-self.max_seq_len:]
            else:
                padding = np.zeros((self.max_seq_len - len(visits_data), len(temporal_features)))
                visits_data = np.vstack([padding, visits_data])
            
            X_seq.append(visits_data)
            
            # Static data for this patient
            pat_static_data = df_static_norm[df_static_norm['PatientID'] == pid][static_features].values[0]
            X_static.append(pat_static_data)

            # Target: Max risk label in history (or last visit)
            if 'RiskLabel' in patient_visits.columns:
                last_risk = patient_visits.iloc[-1]['RiskLabel']
                y.append(last_risk)

        if len(y) > 0:
            return np.array(X_seq), np.array(X_static), np.array(y)
        else:
            return np.array(X_seq), np.array(X_static), None

    def transform_baseline(self, df_static, df_temporal):
        # Feature Engineering for XGBoost (Aggregation)
        
        # Normalize first? XGBoost doesn't strictly need it, but good for consistency if mixing
        # But usually trees handle raw features well. Let's stick to raw for interpretability unless needed.
        # Actually, let's use the normalized ones for consistency with the Deep Learning model comparison if desired,
        # but for pure XGBoost performance, raw is fine. Let's use RAW for XGBoost for better SHAP interpretability on original scale.

        temporal_features = ['Tremor', 'Rigidity', 'Bradykinesia', 'CognitiveScore']
        
        # Aggregate temporal features
        agg_funcs = ['mean', 'max', 'last', 'std']
        df_agg = df_temporal.groupby('PatientID')[temporal_features].agg(agg_funcs)
        
        # Flatten columns
        df_agg.columns = ['_'.join(col).strip() for col in df_agg.columns.values]
        
        # Merge with static
        df_merged = pd.merge(df_static, df_agg, on='PatientID', how='inner')
        
        # Define Features and Target
        # target_col = 'RiskLabel' 
        
        feature_cols = [c for c in df_merged.columns if c not in ['PatientID', 'RiskLabel', 'RiskProbability']]
        
        if 'RiskLabel' in df_temporal.columns:
            # Get target from last visit
            last_visit_target = df_temporal.sort_values('VisitMonth').groupby('PatientID')['RiskLabel'].last()
            df_merged = pd.merge(df_merged, last_visit_target, on='PatientID')
            return df_merged[feature_cols], df_merged['RiskLabel']
        else:
            return df_merged[feature_cols], None

if __name__ == "__main__":
    # Test script
    proc = NeuroTracePreprocessor()
    static = pd.read_csv('data/patients.csv')
    temporal = pd.read_csv('data/temporal.csv')
    
    proc.fit(static, temporal)
    X_seq, X_static, y = proc.transform_transformer(static, temporal)
    print(f"Transformer Data Shapes: Seq={X_seq.shape}, Static={X_static.shape}, Y={y.shape}")
    
    X_base, y_base = proc.transform_baseline(static, temporal)
    print(f"Baseline Data Shapes: X={X_base.shape}, Y={y_base.shape}")

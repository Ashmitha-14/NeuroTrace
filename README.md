# NeuroTrace

NeuroTrace is an AI-driven clinical decision-support system that estimates the risk of neurological disorders using patient data and machine-learning models.

## Features
- **Synthetic Data Generation**: Simulates patient records and temporal symptom progression.
- **Risk Prediction**: Uses a transformer-based model for sequence analysis and an ensemble baseline.
- **Explainability**: Provides SHAP-based explanations for risk scores.
- **Interactive Dashboard**: Streamlit-based UI for clinicians.

## Installation

1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip3 install -r requirements.txt
    ```

## Usage

### 1. Train Models (Optional - Pre-trained models included)
```bash
python3 src/data/data_generator.py
python3 src/models/train_baseline.py
python3 src/models/train_transformer.py
```

### 2. Start Backend API
```bash
python3 src/api/app.py
```

### 3. Start Dashboard
```bash
streamlit run src/dashboard/app.py
```

## Project Structure
- `src/`: Source code.
- `data/`: Synthetic datasets.
- `models_saved/`: Trained models.

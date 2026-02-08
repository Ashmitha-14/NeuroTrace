# NeuroTrace: AI-Driven Neurological Risk Prediction

**NeuroTrace** is an advanced clinical decision-support system designed to revolutionize the early detection of neurological disorders, such as Parkinson’s disease and Alzheimer’s. By leveraging longitudinal patient data and state-of-the-art machine learning models, NeuroTrace identifies subtle patterns in symptom progression that often precede clinical diagnosis.

## The Challenge
Neurological conditions are notoriously difficult to diagnose in their early stages. Clinicians often rely on subjective assessments and infrequent patient visits, missing the critical window for early intervention. Traditional diagnostic methods typically focus on point-in-time analysis, failing to capture the complex, temporal evolution of symptoms that defines these progressive disorders.

## The Solution
NeuroTrace addresses this gap by analyzing time-series data of clinical scores (e.g., UPDRS for motor function, MMSE for cognition) alongside static demographic factors. At its core, the system employs a **Transformer-based deep learning architecture**. Unlike standard models, the Transformer excels at processing sequential data, enabling it to learn long-term dependencies and detect irregularities in symptom trajectories across multiple patient visits. This allows the system to estimate the risk of future neurological decline with high precision.

## Explainable & Adaptive AI
Crucially, NeuroTrace is designed not just to predict, but to explain. Recognising that "black box" AI is insufficient for medical practice, the system integrates **SHAP (SHapley Additive exPlanations)** to provide transparent, actionable insights. For every risk score generated, NeuroTrace decomposes the prediction to show exactly which factors—such as a specific acceleration in tremor severity or a gradual cognitive dip—contributed to the result. This transparency empowers clinicians to trust the AI's recommendations.

Furthermore, NeuroTrace features a **Continual Learning** simulation. As new patient data and verified outcomes are collected, the system is designed to retrain and update its models, ensuring that its predictive capabilities evolve and improve over time without catastrophic forgetting.

## Key Features
- **Transformer-Based Prediction**: Utilizes self-attention mechanisms to analyze complex, sequential medical histories.
- **Ensemble Baseline**: Includes Gradient Boosting classifiers for robust performance benchmarking.
- **Synthetic Clinical Data Generator**: Creates realistic, multi-year patient records with variable disease progression rates for development and testing.
- **Interactive Clinician Dashboard**: A user-friendly Streamlit interface for visualizing patient risk profiles and exploring SHAP-based explanations.
- **RESTful API**: A Flask-based backend architecture designed for seamless integration into hospital IT systems.

## Installation & Setup

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/YOUR_USERNAME/NeuroTrace.git
    cd NeuroTrace
    ```

2.  **Install Dependencies**
    ```bash
    pip3 install -r requirements.txt
    ```

## Usage

### 1. Train Models
Generate synthetic data and train both the baseline and Transformer models:
```bash
python3 src/data/data_generator.py
python3 src/models/train_baseline.py
python3 src/models/train_transformer.py
```

### 2. Start the API Server
Launch the Flask backend to serve predictions:
```bash
python3 src/api/app.py
```
*Server runs at http://localhost:5001*

### 3. Launch the Dashboard
Open the interactive UI in your browser:
```bash
streamlit run src/dashboard/app.py
```
*Dashboard runs at http://localhost:8501*

## Project Structure
- `src/api/`: Flask backend endpoints.
- `src/dashboard/`: Streamlit frontend application.
- `src/data/`: Data generation logic.
- `src/models/`: Neural network and ML model definitions.
- `models_saved/`: Serialized trained models and scalers.

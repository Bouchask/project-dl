import streamlit as st
import pandas as pd
import numpy as np
import torch
import os
import joblib
from src.model import Autoencoder
from src.data_loader import FEATURE_NAMES, CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# --- Configuration ---
MODEL_PATH = os.path.join("models", "autoencoder.pth")
SCALER_PATH = os.path.join("models", "scaler.pkl") # Scaler is saved alongside the model
THRESHOLD_PATH = os.path.join("models", "anomaly_threshold.txt") # Assuming we save the threshold

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Helper Functions ---
@st.cache_resource
def load_model():
    """Loads the pre-trained Autoencoder model."""
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found at {MODEL_PATH}. Please train the model first.")
        return None, None
    
    # Load preprocessor to get input_dim
    preprocessor = joblib.load(SCALER_PATH)
    
    # Create a dummy DataFrame with appropriate dtypes for all features
    dummy_data = {col: [0] for col in NUMERICAL_FEATURES}
    dummy_data.update({col: ['placeholder'] for col in CATEGORICAL_FEATURES})
    
    # Add 'attack_type' and 'difficulty_level' since they are dropped in preprocess_data
    dummy_data['attack_type'] = ['normal']
    dummy_data['difficulty_level'] = [0]
    
    # Ensure correct order of columns in dummy_df
    dummy_df = pd.DataFrame(dummy_data, columns=FEATURE_NAMES)
    
    # Apply the same preprocessing steps to the dummy_df (excluding target and difficulty)
    dummy_features = dummy_df.drop(columns=['attack_type', 'difficulty_level'])
    dummy_processed = preprocessor.transform(dummy_features)
    input_dim = dummy_processed.shape[1]

    model = Autoencoder(input_dim=input_dim)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model, preprocessor

@st.cache_resource
def load_threshold():
    """Loads the anomaly threshold."""
    if not os.path.exists(THRESHOLD_PATH):
        st.warning(f"Anomaly threshold not found at {THRESHOLD_PATH}. Using a default value of 0.5. Please ensure the training script saves the threshold.")
        return 0.5 # Default threshold
    with open(THRESHOLD_PATH, 'r') as f:
        threshold = float(f.read())
    return threshold

def preprocess_new_data(df, preprocessor):
    """
    Preprocesses new data using the loaded preprocessor.
    Ensures that the input features match the training features.
    """
    # Ensure all expected feature columns are present, fill missing with 0 or a suitable default
    # And handle any extra columns by dropping them.
    
    # Drop attack_type and difficulty_level if present, as they are not features for AE
    df_features = df.drop(columns=['attack_type', 'difficulty_level'], errors='ignore')
    
    # Ensure correct order and presence of columns used during training
    expected_columns = [col for col in FEATURE_NAMES if col not in ['attack_type', 'difficulty_level']]
    
    # Add missing columns with default value (e.g., 0)
    for col in expected_columns:
        if col not in df_features.columns:
            df_features[col] = 0
            
    # Reorder columns to match the preprocessor's expected input order
    df_features = df_features[expected_columns]

    # Transform the data
    processed_data = preprocessor.transform(df_features)
    return torch.tensor(processed_data, dtype=torch.float32)

def calculate_reconstruction_error(model, data_tensor):
    """Calculates reconstruction error for given data."""
    with torch.no_grad():
        reconstructed_data = model(data_tensor.to(device))
        # Mean Squared Error per sample
        error = torch.mean((reconstructed_data - data_tensor.to(device))**2, dim=1)
    return error.cpu().numpy()

# --- Streamlit UI ---
st.set_page_config(page_title="NSL-KDD Anomaly Detector", layout="wide")

st.title("Intrusion Detection System (IDS) with Autoencoder")
st.markdown("Upload a CSV file of network traffic to detect anomalies.")

# Load model and preprocessor
model, preprocessor = load_model()
anomaly_threshold = load_threshold()

if model is None or preprocessor is None:
    st.stop() # Stop the app if model or preprocessor failed to load

st.sidebar.header("Upload Data")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    st.subheader("Uploaded Data Preview")
    df_uploaded = pd.read_csv(uploaded_file, header=None, names=FEATURE_NAMES)
    st.write(df_uploaded.head())

    st.subheader("Anomaly Detection Results")

    # Preprocess and predict
    processed_tensor = preprocess_new_data(df_uploaded.copy(), preprocessor)
    reconstruction_errors = calculate_reconstruction_error(model, processed_tensor)

    # Determine anomalies
    predictions = (reconstruction_errors > anomaly_threshold).astype(int)
    
    df_results = df_uploaded.copy()
    df_results['reconstruction_error'] = reconstruction_errors
    df_results['prediction'] = np.where(predictions == 1, 'Anomaly', 'Normal')

    st.write(df_results[['reconstruction_error', 'prediction']].head())
    
    # Display anomaly count
    num_anomalies = np.sum(predictions)
    total_records = len(predictions)
    st.info(f"Detected **{num_anomalies}** anomalies out of **{total_records}** records.")

    # Visual gauge for a single record's error (e.g., the first one or a selected one)
    st.subheader("Visual Gauge of Reconstruction Error")
    
    record_idx = st.slider("Select record to visualize:", 0, total_records - 1, 0)
    selected_error = reconstruction_errors[record_idx]
    selected_prediction = df_results.loc[record_idx, 'prediction']

    st.metric(label=f"Record {record_idx} Prediction:", value=selected_prediction)

    # Simple gauge representation
    gauge_value = min(selected_error / (anomaly_threshold * 2), 1.0) # Normalize for gauge
    st.progress(gauge_value)
    st.write(f"Reconstruction Error: **{selected_error:.4f}** (Threshold: **{anomaly_threshold:.4f}**)")

    if selected_error > anomaly_threshold:
        st.error("This record is predicted as **Anomaly**!")
    else:
        st.success("This record is predicted as **Normal**.")
        
else:
    st.info("Please upload a CSV file to begin anomaly detection.")

st.sidebar.markdown("---")
st.sidebar.markdown("Developed by Gemini CLI")

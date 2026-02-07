import os
import subprocess
import argparse
from src.train import train_model
from src.data_loader import get_dataloaders, PROCESSED_DATA_DIR, FEATURE_NAMES, CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from src.model import Autoencoder
import pandas as pd
import numpy as np
import torch

def main():
    parser = argparse.ArgumentParser(description="NSL-KDD Anomaly Detection System")
    parser.add_argument('--train', action='store_true', help='Run the training pipeline.')
    parser.add_argument('--app', action='store_true', help='Launch the Streamlit application.')
    args = parser.parse_args()

    if not (args.train or args.app):
        parser.print_help()
        print("\nError: Please specify either --train or --app.")
        return

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.train:
        print("--- Starting Training Pipeline ---")
        # Ensure PROCESSED_DATA_DIR exists for the preprocessor
        os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
        
        # Get dataloaders
        train_loader, test_loader_full, preprocessor, y_test = get_dataloaders(batch_size=512) # Batch size changed to 512
        
        if train_loader is None or test_loader_full is None:
            print("Failed to get data loaders. Exiting training.")
        else:
            # Determine input_dim from the preprocessor output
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

            # Model instantiation
            latent_dim = 32 # latent_dim changed to 32
            dropout_rate = 0.4 # dropout_rate changed to 0.4
            model = Autoencoder(input_dim, latent_dim, dropout_rate).to(device)

            # Training parameters
            num_epochs = 50
            learning_rate = 5e-4 # Learning rate changed to 5e-4
            weight_decay = 1e-3 # L2 regularization changed to 1e-3
            gradient_clipping_norm = 0.5 # Gradient clipping norm changed to 0.5
            scheduler_patience = 5 # Patience for ReduceLROnPlateau
            gaussian_noise_std = 0.01 # Standard deviation for Gaussian noise
            
            # Paths for saving
            models_dir = "models"
            outputs_dir = "outputs"
            model_save_path = os.path.join(models_dir, "autoencoder.pth")
            metrics_save_path = os.path.join(outputs_dir, "training_metrics.json")
            plots_save_dir = outputs_dir

            trained_model, history = train_model(
                model, train_loader, test_loader_full, num_epochs, learning_rate, weight_decay, dropout_rate,
                gradient_clipping_norm, scheduler_patience, gaussian_noise_std, model_save_path, metrics_save_path, plots_save_dir, preprocessor, test_loader_full, y_test
            )
            print("--- Training Pipeline Finished ---")

    if args.app:
        print("--- Launching Streamlit Application ---")
        # Use subprocess to run the Streamlit app
        try:
            subprocess.run(["streamlit", "run", "app.py"])
        except FileNotFoundError:
            print("Error: 'streamlit' command not found.")
            print("Please ensure Streamlit is installed: pip install streamlit")
        print("--- Streamlit Application Closed ---")

if __name__ == "__main__":
    main()

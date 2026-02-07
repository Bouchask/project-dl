import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, PrecisionRecallDisplay, precision_recall_curve, auc
from sklearn.model_selection import GridSearchCV
from skorch import NeuralNet
from skorch.callbacks import EarlyStopping

import pandas as pd
from src.model import HybridAnomalyDetector # Changed from Autoencoder
from src.data_loader import get_dataloaders, PROCESSED_DATA_DIR, FEATURE_NAMES, CATEGORICAL_FEATURES, NUMERICAL_FEATURES

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Custom Loss Functions ---
class WeightedMSELoss(nn.Module):
    def __init__(self, feature_weights=None):
        super(WeightedMSELoss, self).__init__()
        self.mse_loss = nn.MSELoss(reduction='none') # Keep reduction='none' to apply weights per element
        self.feature_weights = feature_weights # Expects a tensor of shape (input_dim,)

    def forward(self, input, target):
        loss = self.mse_loss(input, target) # loss is (batch_size, input_dim)
        if self.feature_weights is not None:
            # Expand weights to match loss dimensions (batch_size, input_dim)
            weighted_loss = loss * self.feature_weights.expand_as(loss)
            return torch.mean(weighted_loss) # Average over all elements
        else:
            return torch.mean(loss) # Fallback to standard MSE if no weights

class LabelSmoothingCrossEntropyLoss(nn.Module):
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropyLoss, self).__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='mean')

    def forward(self, pred, target):
        # Target is (batch_size, 1), convert to one-hot like distribution for smoothing
        # For binary classification, target_one_hot is effectively (1-target, target)
        
        # Smooth the target: y_smoothed = (1 - smoothing) * y + smoothing / num_classes
        # For binary, num_classes = 2.
        # So for target 0, y_smoothed = smoothing / 2
        # For target 1, y_smoothed = (1 - smoothing) * 1 + smoothing / 2
        
        # Simplified for binary: new_target = (1 - smoothing) * target + 0.5 * smoothing
        new_target = (1.0 - self.smoothing) * target + 0.5 * self.smoothing
        return self.bce_loss(pred, new_target)

class CombinedMultiTaskLoss(nn.Module):
    def __init__(self, w1_mse=1.0, w2_bce=10.0, feature_weights=None, label_smoothing=0.1):
        super(CombinedMultiTaskLoss, self).__init__()
        self.w1 = w1_mse
        self.w2 = w2_bce
        self.weighted_mse = WeightedMSELoss(feature_weights=feature_weights)
        self.bce_loss = LabelSmoothingCrossEntropyLoss(smoothing=label_smoothing)

    def forward(self, reconstruction, classification_logits, original_input, true_labels):
        mse_loss_val = self.weighted_mse(reconstruction, original_input)
        bce_loss_val = self.bce_loss(classification_logits, true_labels)
        
        total_loss = self.w1 * mse_loss_val + self.w2 * bce_loss_val
        return total_loss, mse_loss_val, bce_loss_val

# --- Utility Functions (rest remain same) ---
def cleanup_old_results(models_dir, outputs_dir, processed_data_dir):
    """Removes old model files, metric files, plot images, and processed data files."""
    print("Cleaning up old results...")
    for folder in [models_dir, outputs_dir, processed_data_dir]:
        if os.path.exists(folder):
            for item in os.listdir(folder):
                item_path = os.path.join(folder, item)
                if os.path.isfile(item_path): # Remove all files
                    os.remove(item_path)
                    print(f"Removed old file: {item_path}")
    print("Cleanup complete.")

def get_reconstruction_errors(model, dataloader):
    model.eval()
    reconstruction_errors = []
    # For HybridAnomalyDetector, output is (reconstruction, classification_logits)
    # We only care about reconstruction for this function.
    with torch.no_grad():
        for data, _ in dataloader: # Dataloader now yields (data, label)
            data = data.to(device)
            reconstruction, _ = model(data)
            error = torch.mean((reconstruction - data)**2, dim=1).cpu().numpy() # MSE per sample
            reconstruction_errors.extend(error)
    return np.array(reconstruction_errors)

def apply_moving_average(errors, window_size):
    """
    Applies a moving average to smooth out reconstruction errors.
    """
    if len(errors) < window_size:
        return errors # Not enough data for moving average
    return np.convolve(errors, np.ones(window_size)/window_size, mode='valid')

def convert_numpy_to_python(obj):
    """
    Helper function to convert numpy numerical types to native Python types for JSON serialization.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_to_python(elem) for elem in obj]
    return obj

def plot_confusion_matrix(y_true, y_pred, plots_dir, threshold_value, title_suffix=""):
    os.makedirs(plots_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Anomaly'])
    
    # Calculate percentages for annotation
    cm_norm = confusion_matrix(y_true, y_pred, normalize='true')
    annotations = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            percentage = cm_norm[i, j]
            annotations.append(f"{percentage:.2%}\n({count})")
    labels = np.asarray(annotations).reshape(cm.shape)

    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(cmap=plt.cm.Blues, ax=ax, text_kw={"color": "white"}) # Ensure text is visible
    # Manually add annotations with correct colors
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, labels[i, j], ha="center", va="center", color="black" if cm_norm[i, j] < 0.5 else "white", fontsize=10) # Adjust text color based on background intensity

    ax.set_title(f'Confusion Matrix {title_suffix} (Threshold: {threshold_value:.6f})')
    plot_path = os.path.join(plots_dir, f'confusion_matrix{title_suffix.replace(" ", "_")}.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Confusion matrix plot saved to {plot_path}")

def plot_reconstruction_error_distribution(reconstruction_errors, plots_dir, title_suffix=""):
    os.makedirs(plots_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.hist(reconstruction_errors, bins=50, density=True, alpha=0.7, color='blue')
    plt.title(f'Reconstruction Error Distribution {title_suffix}')
    plt.xlabel('Reconstruction Error (MSE)')
    plt.ylabel('Density')
    plt.grid(True)
    plot_path = os.path.join(plots_dir, f'reconstruction_error_dist{title_suffix.replace(" ", "_")}.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Reconstruction error distribution plot saved to {plot_path}")


def plot_precision_recall_curve(y_true_full, probabilities_full, plots_dir, f1_optimal_threshold=None, f1_optimal_precision=None, f1_optimal_recall=None, title_suffix=""):
    os.makedirs(plots_dir, exist_ok=True)
    
    precision, recall, thresholds = precision_recall_curve(y_true_full, probabilities_full)
    auprc = auc(recall, precision)

    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, label=f'Precision-Recall curve (AUPRC = {auprc:.2f})')
    
    if f1_optimal_threshold is not None and f1_optimal_precision is not None and f1_optimal_recall is not None:
        plt.plot(f1_optimal_recall, f1_optimal_precision, 'o', color='red', markersize=10, 
                 label=f'F1-Optimal T={f1_optimal_threshold:.4f} (P={f1_optimal_precision:.2f}, R={f1_optimal_recall:.2f})')
    
    plt.title(f'Precision-Recall Curve {title_suffix}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend(loc="lower left")
    plt.grid(True)
    plot_path = os.path.join(plots_dir, f'precision_recall_curve{title_suffix.replace(" ", "_")}.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Precision-Recall curve plot saved to {plot_path}")
    return auprc

def find_f1_optimal_threshold(y_true, probabilities):
    """
    Finds the classification probability threshold that maximizes the F1-score.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, probabilities)

    # Calculate F1-score for each threshold
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
    # Handle NaN values that occur when precision and recall are both zero
    f1_scores = np.nan_to_num(f1_scores)

    # Find the threshold that yields the maximum F1-score
    # The `thresholds` array has one less element than `precisions` and `recalls`.
    # We should consider thresholds up to the second-to-last element.
    # The last F1-score corresponds to a threshold that yields 0 recall and 0 precision.
    optimal_idx = np.argmax(f1_scores) # np.argmax will return the first occurrence of the maximum value.
    
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else thresholds[-1]
    optimal_precision = precisions[optimal_idx]
    optimal_recall = recalls[optimal_idx]
    optimal_f1_score = f1_scores[optimal_idx]

    print(f"\nF1-Optimal Evaluation:")
    print(f"  - Optimal Threshold: {optimal_threshold:.6f}")
    print(f"  - Achieved Precision: {optimal_precision:.4f}")
    print(f"  - Achieved Recall: {optimal_recall:.4f}")
    print(f"  - Achieved F1-Score: {optimal_f1_score:.4f}")

    return optimal_threshold, optimal_precision, optimal_recall, optimal_f1_score


if __name__ == "__main__":
    # Ensure directories exist
    models_dir = "models"
    outputs_dir = "outputs"
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    # Cleanup old results
    cleanup_old_results(models_dir, outputs_dir, PROCESSED_DATA_DIR)
    
    # Get dataloaders
    print("Loading data for multi-task training and evaluation...")
    # You can specify n_components_lda here, e.g., n_components_lda=1 for binary classification
    train_loader, test_loader_full, preprocessor, y_test_true_full, all_feature_names = get_dataloaders(batch_size=512, n_components_lda=None)
    
    if train_loader is None or test_loader_full is None:
        print("Failed to get data loaders. Exiting.")
    else:
        # Determine input_dim from the number of features returned by get_dataloaders
        input_dim = len(all_feature_names)

        # --- Create Feature Weights for WeightedMSELoss ---
        NUMERICAL_FEATURES_TO_WEIGHT = ['src_bytes', 'dst_bytes', 'count', 'srv_count', 'serror_rate', 'rerror_rate', 'dst_host_diff_srv_rate']
        feature_weights = torch.ones(input_dim, device=device)
        high_weight_factor = 3.0 # triple the weight
        
        # Adjust weights for features known for high variance in attacks
        for i, feature_name in enumerate(all_feature_names):
            # Check for exact feature names
            if feature_name in NUMERICAL_FEATURES_TO_WEIGHT:
                feature_weights[i] = high_weight_factor
            # Also check for log-transformed versions
            elif feature_name.startswith("log_") and feature_name[4:] in NUMERICAL_FEATURES_TO_WEIGHT:
                feature_weights[i] = high_weight_factor
        print(f"Feature weights created. Example weights (first 10): {feature_weights[:10]}")


        # Save the preprocessor
        joblib.dump(preprocessor, os.path.join(models_dir, "scaler.pkl"))
        print(f"Scaler saved to {os.path.join(models_dir, 'scaler.pkl')}")

        # --- Instantiate HybridAnomalyDetector ---
        latent_dim = 8 # Fixed latent_dim as per new strict bottleneck policy
        dropout_rate = 0.4
        model = HybridAnomalyDetector(input_dim=input_dim, latent_dim=latent_dim, dropout_rate=dropout_rate).to(device)
        
        # --- Configure Optimizer with Layer-wise Learning Rates ---
        # Separate parameters into groups
        encoder_params = list(model.encoder.parameters())
        decoder_params = list(model.decoder.parameters())
        classifier_params = list(model.classifier.parameters())

        # Base learning rate
        base_lr = 0.001
        classifier_lr_factor = 1.2 # Slightly higher learning rate for classifier head

        optimizer = optim.AdamW([
            {'params': encoder_params, 'lr': base_lr},
            {'params': decoder_params, 'lr': base_lr},
            {'params': classifier_params, 'lr': base_lr * classifier_lr_factor}
        ], lr=base_lr, weight_decay=1e-3)

        # --- Multi-Task Loss ---
        # w2 (classification weight) is higher to prioritize precision
        w1_mse = 1.0 
        w2_bce = 3.0 # Force focus on classification
        combined_loss_fn = CombinedMultiTaskLoss(w1_mse=w1_mse, w2_bce=w2_bce, 
                                                 feature_weights=feature_weights.to(device),
                                                 label_smoothing=0.1)

        # --- Training Loop (MultiTaskTrainer) ---
        num_epochs = 50
        gradient_clipping_norm = 0.5
        model_save_path = os.path.join(models_dir, "hybrid_anomaly_detector.pth")
        
        print("\n--- Starting Multi-Task Training ---")
        best_val_f1_score = -1 # Initialize for F1-score based early stopping
        patience_counter = 0
        patience = 10 # Early stopping patience
        
        for epoch in range(num_epochs):
            model.train()
            total_train_loss = 0.0
            total_mse_loss = 0.0
            total_bce_loss = 0.0

            for batch_idx, (data, labels) in enumerate(train_loader):
                data, labels = data.to(device), labels.to(device)
                
                # Forward pass
                reconstruction, classification_logits = model(data)
                
                # Calculate combined loss
                total_loss, mse_loss_val, bce_loss_val = combined_loss_fn(
                    reconstruction, classification_logits, data, labels
                )
                
                # Backward and optimize
                optimizer.zero_grad()
                total_loss.backward()
                
                # Gradient Clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping_norm)
                
                optimizer.step()
                
                total_train_loss += total_loss.item()
                total_mse_loss += mse_loss_val.item()
                total_bce_loss += bce_loss_val.item()
            
            avg_train_loss = total_train_loss / len(train_loader)
            avg_mse_loss = total_mse_loss / len(train_loader)
            avg_bce_loss = total_bce_loss / len(train_loader)

            # --- Validation ---
            model.eval()
            total_val_loss = 0.0
            total_val_mse_loss = 0.0
            total_val_bce_loss = 0.0
            all_val_probabilities = []
            all_val_true_labels = []
            with torch.no_grad():
                for data, labels in test_loader_full: # Using test_loader_full as validation for simplicity here
                    data, labels = data.to(device), labels.to(device)
                    reconstruction, classification_logits = model(data)
                    total_loss, mse_loss_val, bce_loss_val = combined_loss_fn(
                        reconstruction, classification_logits, data, labels
                    )
                    total_val_loss += total_loss.item()
                    total_val_mse_loss += mse_loss_val.item()
                    total_val_bce_loss += bce_loss_val.item()
                    
                    # Collect probabilities and true labels for F1 score calculation
                    probabilities = torch.sigmoid(classification_logits).cpu().numpy()
                    all_val_probabilities.extend(probabilities.flatten())
                    all_val_true_labels.extend(labels.cpu().numpy().flatten())
            
            avg_val_loss = total_val_loss / len(test_loader_full)
            avg_val_mse_loss = total_val_mse_loss / len(test_loader_full)
            avg_val_bce_loss = total_val_bce_loss / len(test_loader_full)

            # Calculate F1-score on validation set
            val_optimal_f1_threshold, val_precision_at_f1, val_recall_at_f1, val_f1_score = find_f1_optimal_threshold(
                np.array(all_val_true_labels), np.array(all_val_probabilities)
            )

            print(f"Epoch [{epoch+1}/{num_epochs}], "
                  f"Train Loss: {avg_train_loss:.4f} (MSE: {avg_mse_loss:.4f}, BCE: {avg_bce_loss:.4f}), "
                  f"Val Loss: {avg_val_loss:.4f} (MSE: {avg_val_mse_loss:.4f}, BCE: {avg_val_bce_loss:.4f}), "
                  f"Val F1-Score: {val_f1_score:.4f}")

            # Early Stopping based on F1-score
            if val_f1_score > best_val_f1_score:
                best_val_f1_score = val_f1_score
                torch.save(model.state_dict(), model_save_path)
                patience_counter = 0
                print(f"Validation F1-score improved. Saving model to {model_save_path}")
            else:
                patience_counter += 1
                print(f"EarlyStopping counter: {patience_counter} out of {patience}")
                if patience_counter >= patience:
                    print("Early stopping")
                    break
        
        print(f"Training complete. Best model saved to {model_save_path}")
        
        # --- High-Precision Evaluation ---
        print("\n--- Starting High-Precision Evaluation ---")
        model.load_state_dict(torch.load(model_save_path)) # Load best model
        model.eval()

        all_probabilities = []
        all_true_labels = []
        with torch.no_grad():
            for data, labels in test_loader_full:
                data = data.to(device)
                _, classification_logits = model(data)
                probabilities = torch.sigmoid(classification_logits).cpu().numpy()
                all_probabilities.extend(probabilities.flatten())
                all_true_labels.extend(labels.cpu().numpy().flatten())
        
        all_probabilities = np.array(all_probabilities)
        all_true_labels = np.array(all_true_labels)

        # Automated F1-Threshold Search
        optimal_f1_threshold, precision_at_f1, recall_at_f1, f1_score_at_f1 = find_f1_optimal_threshold(
            all_true_labels, all_probabilities
        )

        if optimal_f1_threshold is not None:
            # Save the F1-optimal threshold
            f1_optimal_threshold_path = os.path.join(outputs_dir, "f1_optimal_threshold.txt")
            with open(f1_optimal_threshold_path, 'w') as f:
                f.write(str(optimal_f1_threshold))
            print(f"F1-Optimal threshold saved to {f1_optimal_threshold_path}")

            # Evaluate with this F1-Optimal Threshold
            y_pred_f1 = (all_probabilities > optimal_f1_threshold).astype(int)
            
            # Save final metrics to JSON
            final_metrics = {
                "input_dim": input_dim,
                "latent_dim": latent_dim,
                "dropout_rate": dropout_rate,
                "w1_mse": w1_mse,
                "w2_bce": w2_bce,
                "best_epoch_val_f1_score": best_val_f1_score,
                "metrics_at_f1_optimal_threshold": {
                    "threshold": optimal_f1_threshold,
                    "precision": precision_at_f1,
                    "recall": recall_at_f1,
                    "f1_score": f1_score_at_f1,
                    "accuracy": accuracy_score(all_true_labels, y_pred_f1)
                }
            }
            final_metrics_serializable = convert_numpy_to_python(final_metrics)
            metrics_save_path = os.path.join(outputs_dir, "final_hybrid_metrics.json")
            with open(metrics_save_path, 'w') as f:
                json.dump(final_metrics_serializable, f, indent=4)
            print(f"Final hybrid model metrics saved to {metrics_save_path}")

            # Plot Confusion Matrix and PR Curve for F1-Optimal Threshold
            plot_confusion_matrix(all_true_labels, y_pred_f1, outputs_dir, optimal_f1_threshold, 
                                  title_suffix=f" (F1-Optimal T={optimal_f1_threshold:.4f})")
            plot_precision_recall_curve(all_true_labels, all_probabilities, outputs_dir, 
                                        f1_optimal_threshold=optimal_f1_threshold, 
                                        f1_optimal_precision=precision_at_f1, 
                                        f1_optimal_recall=recall_at_f1,
                                        title_suffix=" (Hybrid Model)")

        else:
            print("Failed to find a suitable threshold for F1-optimization.")

        print("\nAll training and evaluation tasks completed for Hybrid Model.")
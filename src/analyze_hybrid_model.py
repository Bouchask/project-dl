import os
import numpy as np
import torch
import torch.nn as nn
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score, auc, precision_recall_curve
from sklearn.utils import resample # For balanced sub-sampling

import pandas as pd
from src.model import HybridAnomalyDetector
from src.data_loader import get_dataloaders, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, FEATURE_NAMES

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Utility Functions (Copied from train.py/analyze_model.py for self-containment) ---
def apply_moving_average(errors, window_size):
    """
    Applies a moving average to smooth out reconstruction errors.
    This function is kept for compatibility but not strictly used for classification
    outputs unless probabilities are treated like errors.
    """
    if len(errors) < window_size:
        return errors # Not enough data for moving average
    return np.convolve(errors, np.ones(window_size)/window_size, mode='valid')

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
    disp.plot(cmap=plt.cm.Blues, ax=ax)
    
    # Manually add annotations with correct colors
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, labels[i, j], ha="center", va="center", 
                    color="black" if cm_norm[i, j] < 0.5 else "white", # Adjust text color based on background intensity
                    fontsize=10) 

    ax.set_title(f'Confusion Matrix {title_suffix} (Threshold: {threshold_value:.6f})')
    plot_path = os.path.join(plots_dir, f'confusion_matrix{title_suffix.replace(" ", "_")}.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Confusion matrix plot saved to {plot_path}")

def plot_precision_vs_threshold(precision, recall, thresholds, precision_target, save_dir, title_suffix=""):
    """
    Plots Precision vs. Threshold and highlights the target precision.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, precision[:-1], label='Precision')
    plt.plot(thresholds, recall[:-1], label='Recall') # Also plot recall for context
    
    # Highlight target precision
    precision_idx_at_target = np.where(precision[:-1] >= precision_target)[0]
    if len(precision_idx_at_target) > 0:
        # Find the smallest threshold that yields >= target precision
        threshold_at_target_precision = thresholds[precision_idx_at_target[0]]
        recall_at_target_precision = recall[:-1][precision_idx_at_target[0]]
        plt.axvline(x=threshold_at_target_precision, color='r', linestyle='--', 
                    label=f'P = {precision_target:.0%}, R = {recall_at_target_precision:.2f} at T={threshold_at_target_precision:.4f}')
        plt.plot(threshold_at_target_precision, precision_target, 'ro') # Mark the point
        
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title(f'Precision-Recall vs. Threshold {title_suffix}')
    plt.legend()
    plt.grid(True)
    plot_path = os.path.join(save_dir, f'precision_vs_threshold{title_suffix.replace(" ", "_")}.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Precision vs Threshold plot saved to {plot_path}")
    
def generate_and_save_metrics_report(y_true, y_pred, save_dir, threshold_value, report_suffix=""):
    report = classification_report(y_true, y_pred, target_names=['Normal', 'Anomaly'], output_dict=True)
    
    accuracy = accuracy_score(y_true, y_pred)
    precision_anomaly = report['Anomaly']['precision']
    recall_anomaly = report['Anomaly']['recall']
    f1_anomaly = report['Anomaly']['f1-score']

    metrics_str = f"""--- Model Analysis Report {report_suffix} ---

Anomaly Detection Threshold: {threshold_value:.6f}

Classification Report:
{json.dumps(report, indent=4)}

Overall Accuracy: {accuracy:.4f}
Anomaly Precision: {precision_anomaly:.4f}
Anomaly Recall: {recall_anomaly:.4f}
Anomaly F1-Score: {f1_anomaly:.4f}
"""

    report_path = os.path.join(save_dir, f'analysis_metrics_report{report_suffix.replace(" ", "_")}.txt')
    with open(report_path, 'w') as f:
        f.write(metrics_str)
    
    print(f"\n{metrics_str}") # Print to console
    print(f"Metrics report saved to {report_path}")

def plot_precision_recall_curve(y_true_full, probabilities_full, plots_dir, threshold=None, title_suffix=""):
    os.makedirs(plots_dir, exist_ok=True)
    
    precision, recall, thresholds = precision_recall_curve(y_true_full, probabilities_full)
    auprc = auc(recall, precision)

    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, label=f'Precision-Recall curve (AUPRC = {auprc:.2f})')
    
    if threshold is not None:
        # Find the point on the curve closest to the given threshold
        idx = np.abs(thresholds - threshold).argmin()
        plt.plot(recall[idx], precision[idx], 'o', color='red', markersize=10, 
                 label=f'Optimal T={threshold:.4f} (P={precision[idx]:.2f}, R={recall[idx]:.2f})')
    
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

def find_precision_threshold(y_true, probabilities, target_precision=0.95, min_recall_acceptable=0.50):
    """
    Finds the classification probability threshold to hit target precision,
    while maintaining at least a minimum recall.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, probabilities)
    
    precision_optimized_threshold = None
    best_precision_found = -1
    best_recall_at_precision = -1

    candidate_thresholds_info = []
    for i in range(len(thresholds)):
        if recalls[i] >= min_recall_acceptable:
            candidate_thresholds_info.append({
                'threshold': thresholds[i],
                'precision': precisions[i],
                'recall': recalls[i]
            })
    
    filtered_candidates = [
        c for c in candidate_thresholds_info if c['precision'] >= target_precision
    ]

    if filtered_candidates:
        filtered_candidates.sort(key=lambda x: (-x['precision'], -x['recall'], x['threshold']))
        
        precision_optimized_threshold = filtered_candidates[0]['threshold']
        best_precision_found = filtered_candidates[0]['precision']
        best_recall_at_precision = filtered_candidates[0]['recall']
        
        print(f"Found Precision-Targeted Threshold: {precision_optimized_threshold:.6f}")
        print(f"  - Precision at this threshold: {best_precision_found:.4f}")
        print(f"  - Recall at this threshold: {best_recall_at_precision:.4f}")
        
    else:
        print(f"Warning: Could not find a threshold that achieves at least {target_precision:.0%} Precision AND {min_recall_acceptable:.0%} Recall.")
        if candidate_thresholds_info:
            candidate_thresholds_info.sort(key=lambda x: (-x['precision'], -x['recall'], x['threshold']))
            precision_optimized_threshold = candidate_thresholds_info[0]['threshold']
            best_precision_found = candidate_thresholds_info[0]['precision']
            best_recall_at_precision = candidate_thresholds_info[0]['recall']
            print(f"  - Best Precision found with minimum Recall: {best_precision_found:.4f} at Threshold: {precision_optimized_threshold:.6f} (Recall: {best_recall_at_precision:.4f})")
        else:
            print(f"Warning: No thresholds found that achieve even {min_recall_acceptable:.0%} Recall. Returning 0.5 as default.")
            precision_optimized_threshold = 0.5 # Default if no suitable threshold
            best_precision_found = 0.0
            best_recall_at_precision = 0.0

    return precision_optimized_threshold, best_precision_found, best_recall_at_precision


def main():
    print("Starting Hybrid Model analysis with test data...")

    # Define paths
    outputs_dir = "outputs"
    models_dir = "models"
    model_path = os.path.join(models_dir, "hybrid_anomaly_detector.pth")
    metrics_path = os.path.join(outputs_dir, "final_hybrid_metrics.json")
    threshold_path = os.path.join(outputs_dir, "precision_95_threshold.txt")
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    
    os.makedirs(outputs_dir, exist_ok=True) # Ensure outputs directory exists

    # 1. Load preprocessor
    if not os.path.exists(scaler_path):
        print(f"Error: Scaler not found at {scaler_path}. Please run train.py first to generate it.")
        return
    preprocessor = joblib.load(scaler_path)
    print(f"Scaler loaded from {scaler_path}")

    # Determine input_dim from the preprocessor output
    dummy_data = {col: [0] for col in NUMERICAL_FEATURES}
    dummy_data.update({col: ['placeholder'] for col in CATEGORICAL_FEATURES})
    dummy_features_df = pd.DataFrame(dummy_data)
    dummy_processed = preprocessor.transform(dummy_features_df)
    input_dim = dummy_processed.shape[1]

    # 2. Load best parameters for model instantiation
    if not os.path.exists(metrics_path):
        print(f"Error: Final hybrid metrics not found at {metrics_path}. Please run train.py first.")
        return
    with open(metrics_path, 'r') as f:
        final_metrics = json.load(f)
    
    best_latent_dim = final_metrics.get("latent_dim", 8)
    best_dropout_rate = final_metrics.get("dropout_rate", 0.4)
    w1_mse = final_metrics.get("w1_mse", 1.0)
    w2_bce = final_metrics.get("w2_bce", 10.0)

    print(f"Instantiating HybridAnomalyDetector with latent_dim={best_latent_dim}, dropout_rate={best_dropout_rate}")
    model = HybridAnomalyDetector(input_dim=input_dim, latent_dim=best_latent_dim, dropout_rate=best_dropout_rate).to(device)

    # 3. Load trained model state
    if not os.path.exists(model_path):
        print(f"Error: Trained hybrid model not found at {model_path}. Please run train.py first.")
        return
    model.load_state_dict(torch.load(model_path))
    model.eval() # Set model to evaluation mode
    print(f"HybridAnomalyDetector model loaded from {model_path}")

    # 4. Load precision-targeted threshold
    if not os.path.exists(threshold_path):
        print(f"Error: Precision-targeted threshold not found at {threshold_path}. Please run train.py first.")
        return
    with open(threshold_path, 'r') as f:
        precision_optimized_threshold = float(f.read())
    print(f"Precision-Optimized threshold loaded: {precision_optimized_threshold:.6f}")

    # 5. Load test data
    train_loader, test_loader_full, _, y_test_true_full, _ = get_dataloaders(batch_size=512) 
    if test_loader_full is None:
        print("Failed to load test data. Exiting.")
        return
    print("Test data loaded.")

    # 6. Get model predictions (probabilities)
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


    # --- Balanced Testing (Equilibrium) ---
    print("\n--- Performing Balanced Sub-sampling for Evaluation ---")
    
    anomaly_indices = np.where(all_true_labels == 1)[0]
    normal_indices = np.where(all_true_labels == 0)[0]

    min_class_size = min(len(anomaly_indices), len(normal_indices))
    
    if len(normal_indices) > min_class_size:
        normal_indices_sampled = resample(normal_indices,
                                          replace=False,    # Sample without replacement
                                          n_samples=min_class_size,
                                          random_state=42) # For reproducibility
    else:
        normal_indices_sampled = normal_indices
        
    if len(anomaly_indices) > min_class_size:
        anomaly_indices_sampled = resample(anomaly_indices,
                                           replace=False,
                                           n_samples=min_class_size,
                                           random_state=42)
    else:
        anomaly_indices_sampled = anomaly_indices
    
    balanced_indices = np.concatenate([normal_indices_sampled, anomaly_indices_sampled])
    np.random.shuffle(balanced_indices)

    y_test_true_balanced = all_true_labels[balanced_indices]
    probabilities_balanced = all_probabilities[balanced_indices]
    
    print(f"Balanced test set created with {len(y_test_true_balanced)} samples ({min_class_size} Normal, {min_class_size} Anomaly).")

    # 7. Generate and save outputs for Balanced Test Set
    print(f"\n--- Evaluating on Balanced Test Set with Precision-Optimized Threshold ({precision_optimized_threshold:.6f}) ---")
    y_pred_balanced = (probabilities_balanced > precision_optimized_threshold).astype(int)
    
    plot_confusion_matrix(y_test_true_balanced, y_pred_balanced, outputs_dir, 
                                   precision_optimized_threshold, title_suffix=f" (Balanced Test, P-Opt T={precision_optimized_threshold:.4f})")
    
    generate_and_save_metrics_report(y_test_true_balanced, y_pred_balanced, outputs_dir, 
                                     precision_optimized_threshold, report_suffix=" (Balanced Test, P-Opt T)")

    # 8. Generate and save outputs for Full Test Set (using the same threshold for consistency)
    print(f"\n--- Evaluating on Full Test Set with Precision-Optimized Threshold ({precision_optimized_threshold:.6f}) ---")
    y_pred_full = (all_probabilities > precision_optimized_threshold).astype(int)
    
    plot_confusion_matrix(all_true_labels, y_pred_full, outputs_dir, 
                                   precision_optimized_threshold, title_suffix=f" (Full Test, P-Opt T={precision_optimized_threshold:.4f})")
    
    generate_and_save_metrics_report(all_true_labels, y_pred_full, outputs_dir, 
                                     precision_optimized_threshold, report_suffix=" (Full Test, P-Opt T)")
    
    plot_precision_vs_threshold(precisions=precision_recall_curve(all_true_labels, all_probabilities)[0], 
                                recalls=precision_recall_curve(all_true_labels, all_probabilities)[1], 
                                thresholds=precision_recall_curve(all_true_labels, all_probabilities)[2], 
                                precision_target=0.95, save_dir=outputs_dir,
                                title_suffix=" (Full Test Set, Hybrid Model)")
    
    plot_precision_recall_curve(all_true_labels, all_probabilities, outputs_dir, precision_optimized_threshold,
                                title_suffix=" (Full Test Set, Hybrid Model)")

    print("\nHybrid Model analysis completed.")

if __name__ == "__main__":
    main()
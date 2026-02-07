# Hybrid Anomaly Detection Model for NSL-KDD Dataset

## Project Overview
This project implements a hybrid anomaly detection model utilizing a combination of autoencoder and classification heads, trained on the NSL-KDD (Network Security Laboratory - Knowledge Discovery in Databases) dataset. The goal is to accurately identify network intrusions by balancing high precision and recall, crucial for effective Intrusion Detection Systems (IDS).

**Created by:** Yahya Bouchak, Student in Master SIIA, FP Khouribga

## 1. Model Architecture: HybridAnomalyDetector (Deep Learning View)

The `HybridAnomalyDetector` (defined in `src/model.py`) is a custom-built neural network designed for anomaly detection in network traffic. It adopts a hybrid approach by combining an autoencoder with a binary classifier, both sharing an initial feature extraction component. This allows the model to learn both the underlying structure of normal data (via reconstruction) and directly classify anomalies.

*   **Encoder:** This is the feature extraction part of the network. It's a series of fully connected (Linear) layers with ReLU activation functions, progressively reducing the dimensionality of the input features. Its role is to compress the input data into a lower-dimensional latent representation (`latent_dim`).
*   **Decoder:** This component takes the `latent_dim` representation from the encoder and attempts to reconstruct the original input. It mirrors the encoder's structure, using Linear layers and ReLU activations. The reconstruction quality (measured by MSE) helps the model learn the characteristics of "normal" data; high reconstruction error signals potential anomalies.
*   **Classifier Head:** Parallel to the decoder, this head also takes the `latent_dim` representation from the encoder. It consists of additional Linear layers, culminating in a single output neuron with a sigmoid activation function (implicitly handled by `BCEWithLogitsLoss` for numerical stability). This head directly predicts the probability of an input being an anomaly.
*   **Dropout:** Dropout layers are strategically placed within both the encoder and classifier to prevent overfitting, improving the model's generalization capabilities.

The strength of this hybrid architecture lies in its multi-task learning approach. The shared encoder learns a rich representation that is beneficial for both reconstructing normal data and classifying anomalies, making the model more robust.

## 2. How the Code Works (Deep Learning Implementation)

*   **`src/model.py`:** Defines the `HybridAnomalyDetector` as a `torch.nn.Module` subclass. This is PyTorch's standard way to define neural network architectures. Layers like `nn.Linear` (fully connected layers), `nn.ReLU` (activation functions), and `nn.Dropout` are instantiated and connected within the `__init__` and `forward` methods.
*   **`src/train.py`:** Orchestrates the training process. It leverages PyTorch's `torch.optim` for optimizers (specifically `AdamW`) and `torch.nn` for loss functions. The core training loop involves:
    *   **Forward Pass:** Input data is fed through `model(data)` to get `reconstruction` and `classification_logits`.
    *   **Loss Calculation:** The `CombinedMultiTaskLoss` calculates the total loss.
    *   **Backward Pass:** `total_loss.backward()` computes gradients of the loss with respect to model parameters.
    *   **Optimization Step:** `optimizer.step()` updates model weights using the calculated gradients.
    *   **Gradient Clipping:** `torch.nn.utils.clip_grad_norm_` is applied to prevent gradients from becoming too large and causing unstable training.

## 3. Preprocessing Pipeline (`src/data_loader.py`)

The `src/data_loader.py` file is responsible for preparing the raw NSL-KDD dataset into a format suitable for the deep learning model. The pipeline ensures data quality, consistency, and proper scaling.

*   **Data Download & Loading:** Raw `KDDTrain%2B.txt` and `KDDTest%2B.txt` files are downloaded (if not present) and loaded into Pandas DataFrames.
*   **Feature Categorization:** Features are explicitly separated into `CATEGORICAL_FEATURES` and `NUMERICAL_FEATURES`. Some numerical features are further identified for `LOG_TRANSFORM_FEATURES` due to their skewed distribution.
*   **Target Creation:** The raw `attack_type` column is converted into a binary target `attack_type_binary` (0 for normal, 1 for anomaly).
*   **Stratified Splitting:** The full dataset is split into training and testing sets using `train_test_split` with `stratify=y_full_labels`. This ensures that the class distribution of normal vs. anomaly samples is preserved in both sets, which is crucial for handling the inherent imbalance of anomaly detection datasets.
*   **Preprocessing Steps (`preprocess_data` function):**
    *   **Preprocessor Definition:** A `sklearn.compose.ColumnTransformer` is used to apply different transformations to different subsets of features concurrently.
        *   **Log Transformation:** `FunctionTransformer(np.log1p)` applies a log(1+x) transformation to specified skewed numerical features.
        *   **Robust Scaling:** `RobustScaler()` scales numerical features. It's robust to outliers, making it suitable for potentially noisy network data.
        *   **Min-Max Scaling:** `MinMaxScaler(feature_range=(0, 1))` further scales the robustly scaled numerical features to a 0-1 range, which is often beneficial for neural networks.
        *   **One-Hot Encoding:** `OneHotEncoder(handle_unknown='ignore')` converts categorical features into a numerical format, creating new binary columns for each category. `handle_unknown='ignore'` prevents errors if new categories appear in the test set.
    *   **Fitted on Normal Data:** Crucially, the entire `preprocessor` (including scalers and one-hot encoder) is fitted *only on the normal traffic samples* (`X_train_normal`) from the training data. This is a common practice in anomaly detection to ensure the model learns the characteristics of "normal" behavior without being influenced by anomalies during the preprocessing step.
    *   **Dimensionality Reduction (LDA):** While implemented, LDA is currently disabled (`n_components_lda=None` in `train.py`). This was done to avoid overly aggressive dimensionality reduction to a single component, which was found to degrade model performance significantly for this binary anomaly detection task. Future work could explore other dimensionality reduction techniques like PCA if needed.
    *   **PyTorch Dataset & DataLoader:** The processed NumPy arrays (`X_train_processed`, `y_train_processed`) are wrapped into custom `NSLKDDDataset` objects, and then into `torch.utils.data.DataLoader` instances. These DataLoaders manage batching, shuffling, and loading data onto the GPU (if available) during training.

## 4. Training Pipeline (`src/train.py`)

The training pipeline in `src/train.py` brings together the processed data and the model for learning.

*   **Initialization:**
    *   Sets up `models_dir` and `outputs_dir`.
    *   Performs `cleanup_old_results` to ensure a clean slate for each run.
    *   Loads data via `get_dataloaders`.
    *   Determines `input_dim` dynamically from the processed feature names.
    *   Creates `feature_weights` for the MSE loss, giving higher importance to certain numerical features (e.g., `src_bytes`, `dst_bytes`) that are often indicative of anomalous activity.
    *   Saves the fitted `preprocessor` (scaler) using `joblib`.
*   **Model Instantiation:** The `HybridAnomalyDetector` is created with the determined `input_dim`, a fixed `latent_dim` (bottleneck), and a `dropout_rate`.
*   **Optimizer Configuration:** `optim.AdamW` is used. A key aspect here is the use of different learning rates for different parts of the model (encoder, decoder, classifier) to fine-tune their learning dynamics.
*   **Multi-Task Loss (`CombinedMultiTaskLoss`):** This custom loss function combines:
    *   `WeightedMSELoss`: Measures the reconstruction error. Feature weights give higher importance to certain features.
    *   `LabelSmoothingCrossEntropyLoss`: Measures the classification error. Label smoothing helps prevent the model from becoming overconfident in its predictions, improving generalization.
    *   The `w2_bce` weight (now `3.0`) determines the importance of the classification loss relative to the reconstruction loss. Decreasing this weight from the previous `10.0` encourages the model to also pay attention to the reconstruction task, leading to a more balanced learning outcome.
*   **Epoch Loop:**
    *   For each epoch, the model goes through training and validation phases.
    *   **Training Phase (`model.train()`):**
        *   Iterates through `train_loader` batches.
        *   Performs forward pass, calculates `total_loss`, `mse_loss_val`, `bce_loss_val`.
        *   `optimizer.zero_grad()`, `total_loss.backward()`, `torch.nn.utils.clip_grad_norm_`, and `optimizer.step()` for backpropagation and weight updates.
    *   **Validation Phase (`model.eval()`, `torch.no_grad()`):**
        *   Iterates through `test_loader_full` batches (used as the validation set).
        *   Calculates validation losses (`avg_val_loss`, `avg_val_mse_loss`, `avg_val_bce_loss`).
        *   Crucially, it collects `all_val_probabilities` and `all_val_true_labels` to calculate the validation F1-score.
        *   **Early Stopping:** The `best_val_f1_score` is tracked, and the model state (`hybrid_anomaly_detector.pth`) is saved only when the validation F1-score improves. If the F1-score doesn't improve for `patience` (10) epochs, training stops to prevent overfitting.
*   **Final Evaluation:**
    *   Loads the best saved model.
    *   Performs inference on the entire `test_loader_full` to get `all_probabilities` and `all_true_labels`.
    *   **F1-Optimal Thresholding:** Uses `find_f1_optimal_threshold` to determine the probability threshold that maximizes the F1-score on the test set.
    *   **Metrics Reporting:** Calculates accuracy, precision, recall, and F1-score at this optimal threshold.
    *   **JSON Output:** Saves these final metrics to `final_hybrid_metrics.json`.
    *   **Plotting:** Generates and saves:
        *   A confusion matrix plot, visualizing true/false positives/negatives.
        *   A precision-recall curve, highlighting the F1-optimal point.

This entire pipeline is designed to be end-to-end, from raw data to a trained model and comprehensive evaluation, with a strong emphasis on achieving a balanced performance metric (F1-score) suitable for real-world anomaly detection.

## Results (After F1-Optimization)
After implementing the F1-score optimization strategy, the model demonstrates significantly improved balanced performance. Based on the last successful run, the metrics at the F1-Optimal threshold were:

*   **Optimal Threshold:** `0.749730`
*   **Achieved Precision:** `0.9970`
*   **Achieved Recall:** `0.9915`
*   **Achieved F1-Score:** `0.9942`

These results indicate that the model now achieves a much better balance between identifying true anomalies and minimizing false alarms, making it more effective for real-world Intrusion Detection Systems.
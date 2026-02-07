import os
import requests
import tarfile
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, MinMaxScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# Define file paths
DATA_DIR = "data"
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# NSL-KDD dataset URLs
NSL_KDD_URL = "https://www.unb.ca/cic/datasets/nsl-kdd.html" # Informational URL
KDDTRAIN_URL = "https://raw.githubusercontent.com/HoaNP/NSL-KDD-DataSet/master/KDDTrain%2B.txt"
KDDTEST_URL = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest%2B.txt"

# NSL-KDD original file names (from URL basename)
KDDTRAIN_FILE = "KDDTRAIN%2B.txt"
KDDTEST_FILE = "KDDTEST%2B.txt"

# Column names for the NSL-KDD dataset
# From: http://www.unb.ca/cic/datasets/nsl-kdd.html
FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "attack_type", "difficulty_level"
]

CATEGORICAL_FEATURES = [

    "protocol_type", "service", "flag"

]

NUMERICAL_FEATURES = [

    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "hot",

    "num_failed_logins", "num_compromised", "num_root", "num_file_creations",

    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",

    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",

    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",

    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",

    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",

    "dst_host_srv_serror_rate", "dst_host_rerror_rate",

    "dst_host_srv_rerror_rate", "land", "logged_in", "is_host_login",

    "is_guest_login", "urgent", "root_shell", "su_attempted", "num_shells",

    "num_access_files", "num_outbound_cmds"

]

# Features identified for log transformation
LOG_TRANSFORM_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "count", "srv_count",
    "dst_host_srv_count", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate" # Add more if needed
]


def download_nslkdd(urls, download_dir):
    """
    Downloads NSL-KDD dataset files from the given URLs to the specified directory.
    """
    os.makedirs(download_dir, exist_ok=True)
    for url in urls:
        filename = os.path.basename(url)
        filepath = os.path.join(download_dir, filename)
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            try:
                response = requests.get(url, stream=True)
                response.raise_for_status()
                with open(filepath, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                print(f"Downloaded {filename}")
            except requests.exceptions.RequestException as e:
                print(f"Error downloading {filename}: {e}")
        else:
            print(f"{filename} already exists, skipping download.")
    
    # NSL-KDD data comes as plain text files, not gzipped or tarred.


def load_nslkdd(filepath, feature_names):
    """
    Loads NSL-KDD dataset from a given filepath.
    """
    try:
        df = pd.read_csv(filepath, header=None, names=feature_names, delimiter=',')
        return df
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

class NSLKDDDataset(Dataset):
    def __init__(self, data, labels=None):
        self.data = torch.tensor(data, dtype=torch.float32)
        if labels is not None:
            self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1) # For BCEWithLogitsLoss
        else:
            self.labels = None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.data[idx], self.labels[idx]
        else:
            return self.data[idx]

def preprocess_data(df_train, df_test, numerical_features, categorical_features, target_column='attack_type_binary', n_components_lda=None):
    """
    Preprocesses the NSL-KDD dataset: handles categorical features with OneHotEncoder,
    scales numerical features with RobustScaler and MinMaxScaler.
    Includes log-transformation for skewed numerical features.
    
    This version expects df_train and df_test to already have a binary 'attack_type_binary'.
    The preprocessor is fit only on normal traffic from df_train.
    """
    
    # Separate features and target
    X_train = df_train.drop(columns=[target_column, 'difficulty_level'])
    y_train = df_train[target_column] # Already binary

    X_test = df_test.drop(columns=[target_column, 'difficulty_level'])
    y_test = df_test[target_column] # Already binary
    
    # Explicitly convert categorical columns to string type
    for col in categorical_features:
        X_train[col] = X_train[col].astype(str)
        X_test[col] = X_test[col].astype(str)

    # Identify normal traffic for training the autoencoder (where y_train is 0)
    X_train_normal = X_train[y_train == 0]

    # Create separate lists for log-transformed and other numerical features
    numerical_features_log = [f for f in numerical_features if f in LOG_TRANSFORM_FEATURES]
    numerical_features_other = [f for f in numerical_features if f not in LOG_TRANSFORM_FEATURES]


    # Create a preprocessor pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('log_transform_pipeline', Pipeline([
                ('log1p', FunctionTransformer(np.log1p, validate=False)), # Apply log1p transformation
                ('robust', RobustScaler()),
                ('minmax', MinMaxScaler(feature_range=(0, 1)))
            ]), numerical_features_log),
            ('num_other_pipeline', Pipeline([
                ('robust', RobustScaler()),
                ('minmax', MinMaxScaler(feature_range=(0, 1)))
            ]), numerical_features_other),
            ('cat_pipeline', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )

    # Fit preprocessor on normal training data ONLY
    preprocessor.fit(X_train_normal)

    # Transform all training and test data
    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Apply LDA if n_components_lda is specified
    if n_components_lda is not None:
        print(f"Applying LDA with {n_components_lda} components...")
        lda = LinearDiscriminantAnalysis(n_components=n_components_lda)
        
        # Fit LDA on the processed training data and its labels
        # Ensure y_train is a 1D array for LDA.fit
        lda.fit(X_train_processed, y_train) 
        
        X_train_processed = lda.transform(X_train_processed)
        X_test_processed = lda.transform(X_test_processed)
        
        # Update feature names to reflect LDA components
        all_feature_names = [f"lda_component_{i}" for i in range(n_components_lda)]
        print(f"Data dimensionality reduced to {X_train_processed.shape[1]} after LDA.")
    else:
        # Generate all feature names after preprocessing if LDA is not applied
        all_feature_names = []
        # Collect names from log_transform_pipeline
        if 'log_transform_pipeline' in preprocessor.named_transformers_:
            all_feature_names.extend([f"log_{name}" for name in numerical_features_log])
        
        # Collect names from num_other_pipeline
        if 'num_other_pipeline' in preprocessor.named_transformers_:
            all_feature_names.extend(numerical_features_other)
            
        # Collect names from categorical features
        if 'cat_pipeline' in preprocessor.named_transformers_:
            ohe_feature_names = preprocessor.named_transformers_['cat_pipeline'].get_feature_names_out(categorical_features)
            all_feature_names.extend(list(ohe_feature_names))

    print(f"X_train_processed min: {X_train_processed.min():.4f}, max: {X_train_processed.max():.4f}")
    return X_train_processed, y_train.values, X_test_processed, y_test.values, preprocessor, all_feature_names


def get_dataloaders(batch_size=32, n_components_lda=None):
    """
    Orchestrates the data downloading, preprocessing, and creation of PyTorch DataLoaders.
    Refactored to handle class imbalance with stratified split, and prepare for multi-task training.
    """
    print("Starting data pipeline (with stratified split for multi-task training)...")
    
    # Download data
    download_nslkdd(urls=[KDDTRAIN_URL, KDDTEST_URL], download_dir=RAW_DATA_DIR)
    
    # Load data
    train_filepath = os.path.join(RAW_DATA_DIR, KDDTRAIN_FILE)
    test_filepath = os.path.join(RAW_DATA_DIR, KDDTEST_FILE)

    df_train_raw = load_nslkdd(train_filepath, FEATURE_NAMES)
    df_test_raw = load_nslkdd(test_filepath, FEATURE_NAMES)

    if df_train_raw is None or df_test_raw is None:
        print("Failed to load NSL-KDD data. Exiting.")
        return None, None, None, None, None

    # Concatenate dataframes
    df_full = pd.concat([df_train_raw, df_test_raw], ignore_index=True)
    print(f"Concatenated dataset shape: {df_full.shape}")

    # Target Refinement: Map attack_type to binary (0 for Normal, 1 for Anomaly)
    df_full['attack_type_binary'] = df_full['attack_type'].apply(lambda x: 0 if x == 'normal' else 1)
    
    # Print initial class distribution (Validation Step)
    print("\n--- Initial Full Dataset Class Distribution (before stratified split) ---")
    print(df_full['attack_type_binary'].value_counts())
    print(df_full['attack_type_binary'].value_counts(normalize=True) * 100)

    # Prepare data for stratified split
    X_full_features = df_full.drop(columns=['attack_type', 'difficulty_level'])
    y_full_labels = df_full['attack_type_binary']
    
    # Stratified Split
    X_train_strat, X_test_strat, y_train_strat, y_test_strat = train_test_split(
        X_full_features, y_full_labels, test_size=0.2, random_state=42, stratify=y_full_labels
    )

    # Reconstruct dataframes with target for preprocess_data
    df_train_stratified = X_train_strat.copy()
    df_train_stratified['attack_type_binary'] = y_train_strat
    df_train_stratified['difficulty_level'] = df_full.loc[X_train_strat.index, 'difficulty_level']

    df_test_stratified = X_test_strat.copy()
    df_test_stratified['attack_type_binary'] = y_test_strat
    df_test_stratified['difficulty_level'] = df_full.loc[X_test_strat.index, 'difficulty_level']

    
    # Print stratified split class distributions (Validation Step)
    print("\n--- Stratified Training Set Class Distribution ---")
    print(df_train_stratified['attack_type_binary'].value_counts())
    print(df_train_stratified['attack_type_binary'].value_counts(normalize=True) * 100)

    print("\n--- Stratified Test Set Class Distribution ---")
    print(df_test_stratified['attack_type_binary'].value_counts())
    print(df_test_stratified['attack_type_binary'].value_counts(normalize=True) * 100)

    # Preprocess data using the stratified splits
    X_train_processed_full, y_train_processed_full, X_test_processed_full, y_test_processed_full, preprocessor, all_feature_names = preprocess_data(
        df_train_stratified, df_test_stratified, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, target_column='attack_type_binary', n_components_lda=n_components_lda
    )
    
    # Create PyTorch Datasets and DataLoaders for Multi-Task Training
    train_dataset_full = NSLKDDDataset(X_train_processed_full, y_train_processed_full) 
    test_dataset_full = NSLKDDDataset(X_test_processed_full, y_test_processed_full) # Test set also includes labels for evaluation
    
    train_loader_full = DataLoader(train_dataset_full, batch_size=batch_size, shuffle=True)
    test_loader_full = DataLoader(test_dataset_full, batch_size=batch_size, shuffle=False)

    print("Data pipeline completed (with stratified split for multi-task training).")
    return train_loader_full, test_loader_full, preprocessor, y_test_processed_full, all_feature_names
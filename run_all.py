"""
================================================================
MLOps Pipeline - COMPLETE Development & Deployment 
================================================================

  1. Data Preparation      - Load Cleveland Heart Disease dataset, split, save CSV, upload to GCS
  2. Model Training        - Train Logistic Regression and Random Forest, save PKL, upload to GCS
  3. Model Evaluation      - Test accuracy, save metrics, upload to GCS
  4. Experiment Tracking   - MLflow: compare RF vs LR with CV, log params/metrics/models to GCS
  5. Dockerization         - Build & Push Docker Image
  6. GCP Deployment        - Deploy to Cloud Run
  7. Cleanup               - Delete all GCP resources
  8. REST API Serving      - Flask API with /predict (loads model from GCS)
  9. GCP Setup             - Setup GCP infrastructure

Usage:
  
  python run_all.py --setup          # Setup GCP infrastructure
  python run_all.py --all            # Run steps 1-4 locally + upload to GCS
  python run_all.py --deploy         # Steps 1-4 + build + deploy (end-to-end)
  python run_all.py --serve          # Start local Flask server for testing

================================================================

"""

import os
from pyexpat import model
import sys
import shutil
import json
import argparse
import subprocess
import warnings
from fastapi import params
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
import joblib


warnings.filterwarnings("ignore")

# ╔══════════════════════════════════════════════════════════════╗
# ║                     CONFIGURATION                            ║
# ╚══════════════════════════════════════════════════════════════╝

CONFIG = {
    # GCP Project
    "project_id":       "phrasal-waters-496410-e2",
    "region":           "us-central1",

    # Cloud Storage
    "bucket":           "manswami-mlops-data",
    "gcs_data":         "data",
    "gcs_models":       "models",
    "gcs_metrics":      "metrics",

    # Artifact Registry
    "ar_repo":          "mlops-docker-repo",
    "ar_image":         "heart-disease-serving",

    
    # Cloud Run
    "service_name":     "heart-disease-prediction-api",
    "min_instances":    0,
    "max_instances":    5,
    "memory":           "512Mi",
    "cpu":              "1",

    # Model
    "model_file":       "heart_disease_model.pkl",
    "model_pipeline":   "heart_disease_pipeline.pkl",
    "metrics_file":     "metrics.json",
    "test_size":        0.2,
    "random_state":     42,
    "rf_model_params": {
        "n_estimators": 100,
        "max_depth": 5,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
    },
    "lr_model_params": {
        "max_iter": 1000,
        "C": 1.0
    },

    # Features
    "features":         ["age", "sex", "cp", "trestbps", "chol", "fbs", 
                         "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"],
    "target":           "heart_disease",
    "labels":           ["0", "1"],
}

# Derived
CONFIG["ar_uri"] = (
    f"{CONFIG['region']}-docker.pkg.dev/{CONFIG['project_id']}/"
    f"{CONFIG['ar_repo']}/{CONFIG['ar_image']}"
)
CONFIG["pipeline_root"] = f"gs://{CONFIG['bucket']}/pipeline_root"

# Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "model", "artifacts")
lr_params = None
rf_params = None

def banner(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def run_cmd(cmd, check=True):
    print(f"  $ {cmd}")
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout)
    if r.returncode != 0 and check:
        print(f"  ERROR: {r.stderr}")
        sys.exit(1)
    return r


# ================================================================
# GCS (Google Cloud Storage) HELPERS
# ================================================================
def get_gcs_client():
    """Get a GCS client (returns None if not available)."""
    try:
        from google.cloud import storage
        return storage.Client(project=CONFIG["project_id"])
    except Exception as e:
        print(f"  [GCS] Could not connect: {e}")
        return None


def upload_to_gcs(local_path, gcs_path):
    """Upload a local file to GCS bucket."""
    client = get_gcs_client()
    if not client:
        return False
    try:
        bucket = client.bucket(CONFIG["bucket"])
        blob = bucket.blob(gcs_path)
        blob.upload_from_filename(local_path)
        print(f"  [GCS] Uploaded: gs://{CONFIG['bucket']}/{gcs_path}")
        return True
    except Exception as e:
        print(f"  [GCS] Upload failed for {local_path}: {e}")
        return False


def download_from_gcs(gcs_path, local_path):
    """Download a file from GCS bucket to local path."""
    client = get_gcs_client()
    if not client:
        return False
    try:
        bucket = client.bucket(CONFIG["bucket"])
        blob = bucket.blob(gcs_path)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        blob.download_to_filename(local_path)
        print(f"  [GCS] Downloaded: gs://{CONFIG['bucket']}/{gcs_path}")
        return True
    except Exception as e:
        print(f"  [GCS] Download failed for {gcs_path}: {e}")
        return False


def ensure_gcs_bucket():
    """Create GCS bucket if it doesn't exist."""
    client = get_gcs_client()
    if not client:
        return False
    try:
        bucket = client.bucket(CONFIG["bucket"])
        if not bucket.exists():
            bucket = client.create_bucket(
                CONFIG["bucket"], location=CONFIG["region"]
            )
            print(f"  [GCS] Created bucket: gs://{CONFIG['bucket']}")
        else:
            print(f"  [GCS] Bucket exists: gs://{CONFIG['bucket']}")
        return True
    except Exception as e:
        print(f"  [GCS] Bucket setup failed: {e}")
        return False


def load_data(dataset="both"):
    """Load train/test data from local files or GCS bucket.
    dataset: 'train', 'test', or 'both'
    Returns DataFrame(s) - single or tuple.
    """
    import pandas as pd

    if train_path is None:
        train_path = os.path.join(DATA_DIR, "train.csv")

    train_df = pd.read_csv(train_path)
    X = train_df[CONFIG["features"]].values
    y = train_df[CONFIG["target"]].values


    def _load(name):
        local_path = os.path.join(DATA_DIR, f"{name}.csv") 
        gcs_path = f"{CONFIG['gcs_data']}/{name}.csv"
        if os.path.exists(local_path):
            print(f"  [Data] Loaded {name} from local: {local_path}")
            return pd.read_csv(local_path)
        # Download from GCS
        print(f"  [Data] Local {name} not found, downloading from GCS...")
        if download_from_gcs(gcs_path, local_path):
            print(f"  [Data] Loaded {name} from GCS bucket")
            return pd.read_csv(local_path)
        raise FileNotFoundError(
            f"  {name} data not found locally or in GCS bucket. Run step 1 first."
        )

    if dataset == "both":
        return _load("train"), _load("test")
    return _load(dataset)


def load_model():
    # Try loading from GCS (Cloud Run) or local
    try:
        from google.cloud import storage as gcs
        proj = os.environ.get("GCP_PROJECT_ID", CONFIG["project_id"])
        bkt = os.environ.get("GCS_BUCKET_NAME", CONFIG["bucket"])
        gcs_path = os.environ.get("GCS_MODEL_PATH", f"{CONFIG['gcs_models']}/{CONFIG['model_pipeline']}")
        local = "model/artifacts/heart_disease_pipeline.pkl"
        print(f"Loading model from gs://{bkt}/{gcs_path}")
        gcs.Client(project=proj).bucket(bkt).blob(gcs_path).download_to_filename(local)
        _model = joblib.load(local)
    except Exception:
        local = os.path.join(MODEL_DIR, CONFIG["model_pipeline"])
        if os.path.exists(local):
            _model = joblib.load(local)
        else:
            raise FileNotFoundError(f"No model at {local} or GCS")
    print("Model loaded.")
    return _model


def print_banner(step_num, title):
    """Print a formatted step banner."""
    print(f"\n{'='*60}")
    print(f"  STEP {step_num}: {title}")
    print(f"{'='*60}\n")


def print_header():
    """Print the main header."""
    print("""
    ========================================================
    |  MLOps Pipeline - Development & Deployment           |
    |  Heart Disease Prediction on Google Cloud Platform   |
    ========================================================
    """)


def load_heart_disease_dataset():
    """Download the Cleveland Heart Disease dataset and save as CSV."""
    import pandas as pd
    import io
    import requests

    try:
        df = pd.read_csv("cleveland_heart_disease.csv")
        if df is not None:
            print("\nCleveland Heart diseases dataset loaded successfully from local file.")
    except FileNotFoundError:
        # Download the dataset if local file is not found
        print("\nLocal file not found. Downloading dataset from UCI ML Repository...")
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
        columns = [
            "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", 
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
            ]
        response = requests.get(url) 
        if response.status_code == 200:
            # Load into DataFrame
            df = pd.read_csv(io.StringIO(response.text), names=columns, na_values="?")
        if df is None:
            print("Failed to download dataset.")
            exit(1)
    return df


# Clean and preprocess the dataset
def clean_and_preprocess_data(df):
    '''
      Clean and preprocess the dataset for modeling. This includes:
      - Identifying and handling missing values (if any).   
    '''
    # Count of missing values for every column and total missing values in the dataset
    missing_data = df.isnull().sum()
    columns_with_missing_data = missing_data[missing_data > 0]
    total_missing_data = missing_data.sum()
    if total_missing_data > 0:
        print(f"\nTotal missing values in dataset: {total_missing_data}")
        print("\nColumns with missing values:")
        print(columns_with_missing_data)
    else:
        print("No missing values found in the dataset.")

    # Dropping missing values
    print("\nDropping rows with missing values...")
    processed_df = df.dropna()  

    # Simplify the Target Variable. 'heart_disease' column contains values 0, 1, 2, 3, 4. 
    # For binary classification (Heart Disease: Yes/No), we convert all 1-4 to 1.
    print ("\nConverting Target 'heart_disease' column to binary (0: No Heart Disease, 1: Heart Disease)...")
    processed_df['heart_disease'] = processed_df['heart_disease'].apply(lambda x: 1 if x > 0 else 0)

    
    # Data summary after preprocessing
    print("\nProcessed Dataset Summary:")
    print("-" * 30)
    print(f"Samples : {processed_df.shape[0]}")
    print(f"Columns : {processed_df.shape[1]}")
    print(f"Features: {list(processed_df.columns[:-1])}")
    print(f"Classes : {processed_df['heart_disease'].unique().tolist()}")

    print(f"\nFirst 5 rows:\n")
    print(processed_df.head(5))

    print("\nStatistical Summary:\n")
    print(processed_df.describe())

    print("\nClass Distribution:\n")
    print(processed_df["heart_disease"].value_counts())

    processed_df.to_csv("cleveland_heart_disease_processed.csv", index=False)
    print(f"\nProcessed Dataset saved to: cleveland_heart_disease_processed.csv")

    return processed_df


# Exploratory Data Analysis (EDA)
def perform_eda(df):
    '''
        Perform Exploratory Data Analysis (EDA) on the dataset. This includes:
        - Visualizing the distribution of features and the target variable.
        - Analyzing correlations between features and the target variable.
    '''
    import seaborn as sns
    import matplotlib.pyplot as plt
    import numpy as np

    if not os.path.exists('eda_plots'):
        os.makedirs('eda_plots')

    # --- Helper Function to Save and Show ---
    def export_plot(filename):
        path = os.path.join('eda_plots', f"{filename}.png")
        plt.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Successfully saved: {path}")
        upload_to_gcs(path, f"{CONFIG['gcs_data']}/eda_plots/{filename}.png")
        #plt.show()
    
    # Set the visual style
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams['figure.figsize'] = (12, 8)

    # --- Plot 1: Class Balance ---
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='heart_disease', palette='viridis')
    plt.title('Distribution of Heart Disease (0=Healthy, 1=Disease)')
    plt.xticks([0, 1], ['Healthy', 'Disease'])
    export_plot("01_class_balance")

    # --- Plot 2: Correlation Heatmap ---
    plt.figure(figsize=(12, 10))
    corr_matrix = df.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', center=0)
    plt.title('Feature Correlation Matrix')
    export_plot("02_correlation_heatmap")

    # --- Plot 3: Age Distribution ---
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='age', hue='heart_disease', kde=True, element="step", palette='magma')
    plt.title('Age Distribution by Heart Disease Status')
    export_plot("03_age_distribution")

    # --- Plot 4: Cholestoral vs Age Scatter ---
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='age', y='chol', hue='heart_disease', style='heart_disease', alpha=0.7)
    plt.title('Serum Cholestoral vs. Age')
    export_plot("04_chol_vs_age_scatter")
    
    # --- Plot 5: Chest Pain Type vs Max Heart Rate ---
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='cp', y='thalach', hue='heart_disease', palette='Set2')
    plt.title('Max Heart Rate by Chest Pain Type')
    plt.xlabel('Chest Pain Type (1-4)')
    export_plot("05_cp_vs_thalach_boxplot")

    pass


# ===================================================================
# STEP 1: UCI ML Cleveland Heart Disease Dataset Acquisition and EDA
# ===================================================================
def step_prepare_data():
    """Load Heart Disease dataset, split into train/test, save as CSV."""
    print_banner(1, "UCI ML Cleveland Heart Disease Dataset Acquisition and EDA")

    # Download dataset and save as CSV and load into DataFrame
    banner("Downloading Cleveland Heart diseases dataset from UCI ML Repo...")
    df = load_heart_disease_dataset()
    
    # Data Cleaning and Preprocessing
    banner("Cleaning and preprocessing the dataset...")
    processed_df = clean_and_preprocess_data(df)
   
    # Exploratory Data Analysis (EDA)
    banner("Exploratory Data Analysis (EDA)...")
    perform_eda(processed_df)
   
    # Stratified train/test split
    train_df, test_df = train_test_split(
        processed_df,
        test_size=CONFIG["test_size"],
        random_state=CONFIG["random_state"],
        stratify=processed_df["heart_disease"],
    )

    # Save to CSV
    os.makedirs(DATA_DIR, exist_ok=True)
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"  Train set: {len(train_df)} samples")
    print(f"  Test set:  {len(test_df)} samples")

    # Upload to GCS
    upload_to_gcs(train_path, f"{CONFIG['gcs_data']}/train.csv")
    upload_to_gcs(test_path, f"{CONFIG['gcs_data']}/test.csv")

    print("  [OK] Data preparation complete.")

    return train_df, test_df


# ╔══════════════════════════════════════════════════════════════╗
# ║              STEP 2: MODEL TRAINING                          ║
# ╚══════════════════════════════════════════════════════════════╝

def step_train_model(train_path=None):
    banner("STEP 2: MODEL TRAINING")

    # 1. Setup Export Directory
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    # 2. Load Pre processed Data
    df = pd.read_csv('cleveland_heart_disease_processed.csv')

    # 3. Identify feature types. 'ca' and 'thal' are categorical despite being numeric-coded
    cat_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

    # 4. One-Hot Encoding for categorical variables
    df_final = pd.get_dummies(df, columns=cat_features, drop_first=True)

    # 5. Separate Features and Target and Split into Train/Test
    X = df_final.drop('heart_disease', axis=1)
    y = df_final['heart_disease']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    joblib.dump(list(X_train.columns), os.path.join(MODEL_DIR, 'feature_columns.pkl'))
    
    # 5. SCALING
    scaler = StandardScaler()
    # Fit on train, transform both to prevent data leakage
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 6. MODEL Development
    candidate_models = {
        "Logistic Regression": LogisticRegression(**CONFIG["lr_model_params"]),
        "Random Forest": RandomForestClassifier(**CONFIG["rf_model_params"], random_state=CONFIG["random_state"])
    }

    # 7. TRAINING & EVALUATION
    print(f"{'Model':<20} | {'CV Accuracy':<12} | {'Test Accuracy':<12} | {'ROC-AUC':<8}")
    print("-" * 65)

    for name, model in candidate_models.items():
        # Cross-Validation (5-Fold)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
        
        # Train on full training set
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_proba)
        
        print(f"{name:<20} | {cv_scores.mean():.4f}      | {acc:.4f}        | {roc:.4f}")
        
        # Print Classification Report for detail
        print(f"\nClassification Report for {name}:")
        print(classification_report(y_test, y_pred))
        print("-" * 30)
        

    # Hyper parameter tuning with GridSearchCV
    # --- 7a. Tuning Logistic Regression ---
    print("Tuning Logistic Regression...")
    lr_param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],         # Regularization strength
        'solver': ['lbfgs', 'liblinear']     # Solvers that support L2
    }

    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=1000), 
        lr_param_grid, 
        cv=5, 
        scoring='accuracy',
        n_jobs=-1 # Uses all CPU cores
    )
    lr_grid.fit(X_train_scaled, y_train)

    print(f"Best LR Params: {lr_grid.best_params_}")
    print(f"Best LR CV Accuracy: {lr_grid.best_score_:.4f}")


    # --- 7b. Tuning Random Forest ---
    print("\nTuning Random Forest...")
    rf_param_grid = {
        'n_estimators': [50, 100, 200],      # Number of trees
        'max_depth': [None, 5, 10, 20],      # Depth of trees
        'min_samples_split': [2, 5, 10],     # Min samples to split a node
        'criterion': ['gini', 'entropy']     # Quality of split
    }

    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42), 
        rf_param_grid, 
        cv=5, 
        scoring='accuracy',
        n_jobs=-1
    )
    rf_grid.fit(X_train_scaled, y_train)

    print(f"Best RF Params: {rf_grid.best_params_}")
    print(f"Best RF CV Accuracy: {rf_grid.best_score_:.4f}")

    tuned_candidate_models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, 
            **lr_grid.best_params_  # The ** unpacks the dictionary of best parameters
        ),
        "Random Forest": RandomForestClassifier(
            random_state=42,
            **rf_grid.best_params_  # The ** unpacks the dictionary of best parameters
        )
    }
    global lr_params, rf_params
    lr_params = lr_grid.best_params_
    rf_params = rf_grid.best_params_

    # 8. Model Selection based on CV Accuracy
    best_score = 0
    best_model_name = None
    best_model_obj = None

    print("--- Model Selection based on CV Accuracy ---")

    for name, model in tuned_candidate_models.items():
        # Use Cross-Validation to find the most stable model
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
        mean_score = cv_scores.mean()
        
        print(f"{name}: CV Accuracy = {mean_score:.4f}")
        
        if mean_score > best_score:
            best_score = mean_score
            best_model_name = name
            best_model_obj = model

    # 9. Final Training of the Winner
    print(f"\nWINNER: {best_model_name} with {best_score:.4f} accuracy.")

    # 1. Load Data
    df = pd.read_csv('cleveland_heart_disease_processed.csv')

    # Quick target mapping (assuming heart_disease > 0 is sick)
    df['heart_disease'] = df['heart_disease'].apply(lambda x: 1 if x > 0 else 0)

    X = df.drop(columns=['heart_disease'])
    y = df['heart_disease']

    # 2. Define Feature Types explicitly
    num_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    cat_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

    # 3. Create the Preprocessing Transformer
    # This replaces pd.get_dummies and guarantees column order reproducibility
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_features)
        ]
    )

    # 4. Bundle Preprocessing and the Model into a Single Pipeline
    # (Replace RandomForestClassifier with your tuned best_params_ winner)
    final_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', best_model_obj)
    ])

    # 5. Split and Fit the entire pipeline
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    final_pipeline.fit(X_train, y_train)

    # 6. Save the entire pipeline artifact
    os.makedirs('dist', exist_ok=True)
    model_pipeline_path = os.path.join('dist', 'heart_disease_pipeline.pkl')
    joblib.dump(final_pipeline, model_pipeline_path)
    print("Reproducible pipeline saved successfully to 'dist/heart_disease_pipeline.pkl'") 
    print(f"  Model Pipeline saved -> {model_pipeline_path}")
        
    # Upload to GCS
    upload_to_gcs(model_pipeline_path, f"{CONFIG['gcs_models']}/{CONFIG['model_pipeline']}")

    print("  Training complete.")

    return best_model_obj, model_pipeline_path



# ╔══════════════════════════════════════════════════════════════╗
# ║             STEP 3: MODEL EVALUATION                         ║
# ╚══════════════════════════════════════════════════════════════╝

def step_evaluate_model(model_path=None, test_path=None):
    banner("STEP 3: MODEL EVALUATION")

    if model_path is None:
        model_path = os.path.join(MODEL_DIR, CONFIG["model_file"])
    if test_path is None:
        test_path = os.path.join(DATA_DIR, "test.csv")

    model = load_model()

    # Load Pre processed Data
    df = pd.read_csv('cleveland_heart_disease_processed.csv')
    
    # Separate Features and Target and Split into Train/Test
    X = df.drop('heart_disease', axis=1)
    y = df['heart_disease']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy":           float(accuracy_score(y_test, y_pred)),
        "precision_weighted":  float(precision_score(y_test, y_pred, average="weighted")),
        "recall_weighted":     float(recall_score(y_test, y_pred, average="weighted")),
        "f1_weighted":         float(f1_score(y_test, y_pred, average="weighted")),
    }

    report = classification_report(y_test, y_pred, target_names=CONFIG["labels"])
    cm = confusion_matrix(y_test, y_pred, labels=[int(CONFIG["labels"][0]), int(CONFIG["labels"][1])])

    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision_weighted']:.4f}")
    print(f"  Recall:    {metrics['recall_weighted']:.4f}")
    print(f"  F1 Score:  {metrics['f1_weighted']:.4f}")
    print(f"\n{report}")
    print(f"  Confusion Matrix:\n{cm}")

    # Save metrics
    full = {**metrics, "classification_report": report, "confusion_matrix": cm.tolist()}
    os.makedirs(MODEL_DIR, exist_ok=True)
    metrics_path = os.path.join(MODEL_DIR, CONFIG["metrics_file"])
    with open(metrics_path, "w") as f:
        json.dump(full, f, indent=2)

    upload_to_gcs(metrics_path, f"{CONFIG['gcs_metrics']}/{CONFIG['metrics_file']}")

    print("  Evaluation complete.")
    return metrics


# ╔══════════════════════════════════════════════════════════════╗
# ║          STEP 4: EXPERIMENT TRACKING (MLflow)                   ║
# ╚══════════════════════════════════════════════════════════════╝

def step_experiment_tracking(train_df=None, test_df=None):
    """Compare 3 algorithms using MLflow experiment tracking."""
    print_banner(4, "EXPERIMENT TRACKING (MLflow)")

    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        print("  [SKIP] MLflow not installed. Skipping experiment tracking.")
        print("  Install with: pip install mlflow setuptools<81")
        return None

    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import cross_val_score

   # Load Pre processed Data
    df = pd.read_csv('cleveland_heart_disease_processed.csv')
    
    # Identify feature types. 'ca' and 'thal' are categorical despite being numeric-coded
    cat_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

    # One-Hot Encoding for categorical variables
    df_final = pd.get_dummies(df, columns=cat_features, drop_first=True)

    # Separate Features and Target and Split into Train/Test
    X = df_final.drop('heart_disease', axis=1)
    y = df_final['heart_disease']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 5. SCALING
    scaler = StandardScaler()
    # Fit on train, transform both to prevent data leakage
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)


    # Setup MLflow (tracking metadata local, artifacts on GCS)
    mlflow.set_tracking_uri("mlruns/")
    gcs_artifact_root = f"gs://{CONFIG['bucket']}/mlflow-artifacts"

    experiment = mlflow.get_experiment_by_name("heart-disease-prediction")
    if experiment is None:
        mlflow.create_experiment(
            "heart-disease-prediction", artifact_location=gcs_artifact_root
        )
        mlflow.set_experiment("heart-disease-prediction")
    else:
        mlflow.set_experiment("heart-disease-prediction")

    print("  MLflow tracking URI: mlruns/")
    print(f"  MLflow artifact store: {gcs_artifact_root}")
    print("  Experiment: heart-disease-prediction\n")

    # Define experiments
    global rf_params, lr_params
    experiments = [
        {
            "name": "random_forest",
            "classifier": RandomForestClassifier(**rf_params),
            "params": {**rf_params}
        },
        {
            "name": "logistic_regression",
            "classifier": LogisticRegression(**lr_params),
            "params": {**lr_params},
        }
    ]

    results = []
    for exp in experiments:
        with mlflow.start_run(run_name=f"{exp['name']}_experiment"):
            # Log parameters
            mlflow.log_param("algorithm", exp["name"])
            for k, v in exp["params"].items():
                mlflow.log_param(k, v)

            # Build and train pipeline
            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", exp["classifier"]),
            ])
            pipeline.fit(X_train_scaled, y_train)

            # Evaluate
            train_acc = accuracy_score(y_train, pipeline.predict(X_train_scaled))
            test_acc = accuracy_score(y_test, pipeline.predict(X_test_scaled))
            test_f1 = f1_score(y_test, pipeline.predict(X_test_scaled), average="weighted")
            cv_scores = cross_val_score(pipeline, X_train_scaled, y_train, cv=5)

            # Log metrics
            mlflow.log_metric("train_accuracy", train_acc)
            mlflow.log_metric("test_accuracy", test_acc)
            mlflow.log_metric("test_f1_weighted", test_f1)
            mlflow.log_metric("cv_mean_accuracy", cv_scores.mean())
            mlflow.log_metric("cv_std_accuracy", cv_scores.std())

            # Log model
            mlflow.sklearn.log_model(pipeline, name=exp["name"], serialization_format="skops")

            result = {
                "algorithm": exp["name"],
                "train_acc": round(train_acc, 4),
                "test_acc": round(test_acc, 4),
                "test_f1": round(test_f1, 4),
                "cv_mean": round(cv_scores.mean(), 4),
                "cv_std": round(cv_scores.std(), 4),
                "run_id": mlflow.active_run().info.run_id,
            }
            results.append(result)

            print(f"  {exp['name']:>25s}  |  test_acc={test_acc:.4f}  |  "
                  f"cv={cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    # Summary
    best = max(results, key=lambda x: x["test_acc"])
    print(f"\n  {'='*55}")
    print(f"  EXPERIMENT SUMMARY")
    print(f"  {'='*55}")
    print(f"  {'Algorithm':<25} {'Test Acc':>10} {'Test F1':>10} {'CV Mean':>10}")
    print(f"  {'-'*55}")
    for r in results:
        marker = " <-- BEST" if r["algorithm"] == best["algorithm"] else ""
        print(f"  {r['algorithm']:<25} {r['test_acc']:>10.4f} {r['test_f1']:>10.4f} "
              f"{r['cv_mean']:>10.4f}{marker}")
    print(f"\n  Best model: {best['algorithm']} (accuracy: {best['test_acc']})")
    print(f"  MLflow Run ID: {best['run_id']}")
    print(f"  GCS artifacts: gs://{CONFIG['bucket']}/mlflow-artifacts/")
    print(f"\n  View experiments: mlflow ui --port 5000")
    print(f"  Then open: http://localhost:5000")
    print("  [OK] Experiment tracking complete.")

    # Upload experiment summary to GCS
    summary = {
        "experiment": "heart-disease-prediction",
        "results": results,
        "best_model": best,
    }
    summary_path = "model/artifacts/experiment_summary.json"
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    upload_to_gcs(summary_path, "mlflow-artifacts/experiment_summary.json")

    return results


# ╔══════════════════════════════════════════════════════════════╗
# ║          STEP 5: BUILD & PUSH DOCKER IMAGE                   ║
# ╚══════════════════════════════════════════════════════════════╝

def step_build():
    banner("STEP 5: BUILD & PUSH DOCKER IMAGE")

    # Generate Dockerfile
    dockerfile = os.path.join(BASE_DIR, "Dockerfile")
    with open(dockerfile, "w") as f:
        f.write("""FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY run_all.py .
EXPOSE 8080
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "2", "--timeout", "120", "run_all:flask_app"]
""")
    print(f"  Generated Dockerfile")

    tag = f"{CONFIG['ar_uri']}:latest"
    run_cmd(f'docker build -t {tag} "{BASE_DIR}"')
    run_cmd(f"docker push {tag}")
    print(f"  Image pushed: {tag}")
    return tag


# ╔══════════════════════════════════════════════════════════════╗
# ║          STEP 6: DEPLOY TO CLOUD RUN                         ║
# ╚══════════════════════════════════════════════════════════════╝

def step_deploy():
    banner("STEP 6: DEPLOY TO CLOUD RUN")

    image = f"{CONFIG['ar_uri']}:latest"
    print(f"  Service: {CONFIG['service_name']}")
    print(f"  Image:   {image}")
    if CONFIG['region'] == 'us':
        region = "us-central1"
    cmd = (
        f"gcloud run deploy {CONFIG['service_name']} "
        f"--image {image} "
        f"--region {region} "
        f"--project {CONFIG['project_id']} "
        f"--platform managed --allow-unauthenticated "
        f"--memory {CONFIG['memory']} --cpu {CONFIG['cpu']} "
        f"--min-instances {CONFIG['min_instances']} "
        f"--max-instances {CONFIG['max_instances']} "
        f'--set-env-vars "GCP_PROJECT_ID={CONFIG["project_id"]},'
        f'GCS_BUCKET_NAME={CONFIG["bucket"]},'
        f'GCS_MODEL_PATH={CONFIG["gcs_models"]}/{CONFIG["model_file"]}" '
        f"--port 8080 --quiet"
    )
    run_cmd(cmd)

    r = run_cmd(
        f"gcloud run services describe {CONFIG['service_name']} "
        f"--region {region} --project {CONFIG['project_id']} "
        f"--format 'value(status.url)'",
        check=False,
    )
    url = r.stdout.strip()

    banner("DEPLOYMENT COMPLETE")
    print(f"  URL: {url}")
    print(f'\n  curl -X POST {url}/predict \\')
    print(f'    -H "Content-Type: application/json" \\')
    print(f'    -d \'{{"features": [63,1,1,145,233,1,2,150,0,2.3,3,0,6]}}\'')
    return url


# ╔══════════════════════════════════════════════════════════════╗
# ║          STEP 7: CLEANUP                                     ║
# ╚══════════════════════════════════════════════════════════════╝

def step_cleanup():
    banner("STEP 7: CLEANUP GCP RESOURCES")

    print(f"  Will delete:")
    print(f"    Cloud Run:  {CONFIG['service_name']}")
    print(f"    GCS Bucket: gs://{CONFIG['bucket']}")
    print(f"    AR Images:  {CONFIG['ar_repo']}")

    confirm = input("\n  Type 'yes' to confirm: ")
    if confirm.lower() != "yes":
        print("  Cancelled.")
        return

    run_cmd(f"gcloud run services delete {CONFIG['service_name']} "
            f"--region {CONFIG['region']} --project {CONFIG['project_id']} --quiet", check=False)
    run_cmd(f"gsutil -m rm -r gs://{CONFIG['bucket']}", check=False)
    run_cmd(f"gcloud artifacts docker images list "
            f"{CONFIG['region']}-docker.pkg.dev/{CONFIG['project_id']}/{CONFIG['ar_repo']} "
            f"--format='value(IMAGE)' | while read img; do "
            f"gcloud artifacts docker images delete $img --quiet --delete-tags; done", check=False)

    for d in ["data", "model"]:
        p = os.path.join(BASE_DIR, d)
        if os.path.isdir(p):
            shutil.rmtree(p)
            print(f"    Removed {p}")

    banner("CLEANUP COMPLETE")


# ╔══════════════════════════════════════════════════════════════╗
# ║          STEP 8: FLASK APP (for Cloud Run serving)           ║
# ╚══════════════════════════════════════════════════════════════╝

flask_app = Flask(__name__)
_model = None

def _load_model():
    global _model
    if _model is not None:
        return _model
    # Try loading from GCS (Cloud Run) or local
    try:
        from google.cloud import storage as gcs
        proj = os.environ.get("GCP_PROJECT_ID", CONFIG["project_id"])
        bkt = os.environ.get("GCS_BUCKET_NAME", CONFIG["bucket"])
        gcs_path = os.environ.get("GCS_MODEL_PATH", f"{CONFIG['gcs_models']}/{CONFIG['model_pipeline']}")
        local = "dist/heart_disease_pipeline.pkl"
        print(f"Loading model from gs://{bkt}/{gcs_path}")
        gcs.Client(project=proj).bucket(bkt).blob(gcs_path).download_to_filename(local)
        _model = joblib.load(local)
    except Exception:
        local = os.path.join(MODEL_DIR, CONFIG["model_pipeline"])
        if os.path.exists(local):
            _model = joblib.load(local)
        else:
            raise FileNotFoundError(f"No model at {local} or GCS")
    print("Model loaded.")
    return _model

@flask_app.before_request
def _ensure():
    _load_model()

@flask_app.route("/", methods=["GET"])
def index():
    return jsonify({
        "service": "heart-disease-prediction-api", "version": "2.0.0",
        "platform": "Google Cloud Run",
        "endpoints": {"GET /health": "health",
                    "POST /predict": "predict", "POST /predict/batch": "batch"},
    })

@flask_app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": _model is not None})

@flask_app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON required"}), 400
    features = data.get("features")
    if not features or len(features) != 13:
        return jsonify({"error": "Provide 'features' with 13 values"}), 400

    X = pd.DataFrame([features], columns=CONFIG["features"])
    pred = int(_model.predict(X)[0])
    proba = _model.predict_proba(X)[0]
    return jsonify({
        "prediction": pred,
        "probabilities": dict(zip(CONFIG["labels"], [float(p) for p in proba])),
        "input": dict(zip(CONFIG["features"], features)),
    })

@flask_app.route("/predict/batch", methods=["POST"])
def predict_batch():
    data = request.get_json()
    if not data or not data.get("instances"):
        return jsonify({"error": "Provide 'instances' array"}), 400

    X = np.array(data["instances"])
    preds = _model.predict(X)
    probas = _model.predict_proba(X)
    results = [{
        "prediction": pred,
        "probabilities": dict(zip(CONFIG["labels"], [float(p) for p in proba])),
        "input": dict(zip(CONFIG["features"], inst)),
    } for pred, proba, inst in zip(preds, probas, data["instances"])]
    return jsonify({"predictions": results, "count": len(results)})


# ================================================================
# GUNICORN ENTRY POINT (for Docker / App Engine)
# ================================================================
# This creates the Flask app at module level so gunicorn can import it:
#   gunicorn --bind 0.0.0.0:8080 run_all:app

def create_app():
    """Create Flask app for gunicorn / production serving."""
    import numpy as np
    from flask import Flask, request, jsonify

    application = Flask(__name__)

    # Load model from local or GCS bucket
    _model = None
    try:
        _model = load_model()
    except FileNotFoundError as e:
        print(f"  [WARNING] {e}")

    @application.route("/", methods=["GET"])
    def home():
        return jsonify({
            "service": "heart-disease-prediction-api",
            "version": "2.0.0",
            "status": "healthy",
            "model_loaded": _model is not None,
            "gcs_bucket": f"gs://{CONFIG['bucket']}",
            "endpoints": {
                "GET /": "API info",
                "GET /health": "Health check",
                "GET /data/info": "Dataset info from GCS",
                "POST /predict": "Single prediction",
                "POST /predict/batch": "Batch predictions",
            },
        })

    @application.route("/health", methods=["GET"])
    def health():
        if _model is not None:
            return jsonify({"status": "healthy", "gcs_bucket": CONFIG["bucket"]}), 200
        return jsonify({"status": "unhealthy", "error": "Model not loaded"}), 503

    @application.route("/data/info", methods=["GET"])
    def data_info():
        """Show dataset info loaded from GCS bucket."""
        try:
            train_df = load_data("train")
            test_df = load_data("test")
            return jsonify({
                "gcs_bucket": f"gs://{CONFIG['bucket']}",
                "train": {
                    "source": "gs://" + CONFIG["bucket"] + "/data/train.csv",
                    "samples": len(train_df),
                    "features": list(train_df.columns),
                    "classes": sorted(train_df["species"].unique().tolist()),
                },
                "test": {
                    "source": "gs://" + CONFIG["bucket"] + "/data/test.csv",
                    "samples": len(test_df),
                    "features": list(test_df.columns),
                    "classes": sorted(test_df["species"].unique().tolist()),
                },
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @application.route("/predict", methods=["POST"])
    def predict():
        if _model is None:
            return jsonify({"error": "Model not loaded"}), 503
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data"}), 400
        required = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                    "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({"error": f"Missing fields: {missing}"}), 400
        features = np.array([[data[f] for f in required]])
        prediction = _model.predict(features)[0]
        return jsonify({"prediction": prediction, "input": data})

    @application.route("/predict/batch", methods=["POST"])
    def predict_batch():
        if _model is None:
            return jsonify({"error": "Model not loaded"}), 503
        data = request.get_json()
        if not data or "instances" not in data:
            return jsonify({"error": "Provide 'instances' array"}), 400
        required = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                    "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
        features = np.array([[inst[f] for f in required] for inst in data["instances"]])
        predictions = _model.predict(features).tolist()
        return jsonify({"predictions": predictions, "count": len(predictions)})

    return application


# Create app at module level for gunicorn: gunicorn run_all:app
#app = create_app()


# ╔══════════════════════════════════════════════════════════════╗
# ║          SETUP GCP INFRASTRUCTURE                            ║
# ╚══════════════════════════════════════════════════════════════╝

def step_setup():
    banner("GCP INFRASTRUCTURE SETUP")

    P = CONFIG["project_id"]
    R = CONFIG["region"]
    B = CONFIG["bucket"]
    AR = CONFIG["ar_repo"]

    print("\n  [1/6] Setting project...")
    run_cmd(f"gcloud config set project {P}")

    print("\n  [2/6] Enabling APIs...")
    run_cmd("gcloud services enable aiplatform.googleapis.com storage.googleapis.com "
            "cloudbuild.googleapis.com run.googleapis.com artifactregistry.googleapis.com "
            "cloudresourcemanager.googleapis.com iam.googleapis.com "
            "logging.googleapis.com monitoring.googleapis.com --quiet")

    print("\n  [3/6] Creating GCS bucket...")
    run_cmd(f"gsutil mb -p {P} -l {R} gs://{B} 2>/dev/null || echo '  Bucket exists'", check=False)

    print("\n  [4/6] Creating Artifact Registry...")
    run_cmd(f"gcloud artifacts repositories create {AR} --repository-format=docker "
            f"--location={R} --project={P} --description='MLOps Docker images' 2>/dev/null "
            f"|| echo '  Repo exists'", check=False)

    print("\n  [5/6] Creating service account...")
    SA = f"mlops-pipeline-sa@{P}.iam.gserviceaccount.com"
    run_cmd(f"gcloud iam service-accounts create mlops-pipeline-sa "
            f"--display-name='MLOps Pipeline SA' --project={P} 2>/dev/null "
            f"|| echo '  SA exists'", check=False)

    roles = ["roles/aiplatform.user", "roles/storage.admin", "roles/run.admin",
             "roles/artifactregistry.writer", "roles/cloudbuild.builds.editor",
             "roles/iam.serviceAccountUser"]
    for role in roles:
        run_cmd(f"gcloud projects add-iam-policy-binding {P} "
                f"--member='serviceAccount:{SA}' --role='{role}' --quiet > /dev/null 2>&1",
                check=False)
    print("  IAM roles granted.")

    print("\n  [6/6] Configuring Docker auth...")
    run_cmd(f"gcloud auth configure-docker {R}-docker.pkg.dev --quiet")

    banner("SETUP COMPLETE")
    print(f"  Bucket:   gs://{B}")
    print(f"  AR Repo:  {R}-docker.pkg.dev/{P}/{AR}")
    print(f"  SA:       {SA}")



# ================================================================
# MAIN
# ================================================================
def main():
    print_header()

    parser = argparse.ArgumentParser(description="GCP MLOps Pipeline (Single File)")
    parser.add_argument("--step", type=int, choices=[1,2,3,4,5,6,7], help="Run specific step (1-7)")
    parser.add_argument("--all", action="store_true", help="Run steps 1-3 (local + GCS)")
    parser.add_argument("--deploy", action="store_true", help="Full: steps 1-3 + build + deploy")
    parser.add_argument("--serve", action="store_true", help="Start local Flask server")
    parser.add_argument("--setup", action="store_true", help="Setup GCP infrastructure")
    args = parser.parse_args()

    banner(f"GCP MLOps Pipeline")
    print(f"  Project: {CONFIG['project_id']}  |  Region: {CONFIG['region']}")
    print(f"  Bucket:  gs://{CONFIG['bucket']}")

    if args.setup:
        step_setup()
    elif args.serve:
        banner("LOCAL FLASK SERVER")
        load_model()
        flask_app.run(host="0.0.0.0", port=8080, debug=True)
    elif args.step:
        steps = {
            1: step_prepare_data, 2: step_train_model, 3: step_evaluate_model,
            4: step_experiment_tracking, 5: step_build, 6: step_deploy, 7: step_cleanup,
        }
        steps[args.step]()
    elif args.all:
        train_path, test_path = step_prepare_data()
        _, model_path = step_train_model(train_path)
        metrics = step_evaluate_model(model_path, test_path)
        step_experiment_tracking()
        banner("ALL STEPS COMPLETE")
        print(f"  Accuracy: {metrics['accuracy']:.4f}  |  F1: {metrics['f1_weighted']:.4f}")
        print(f"  Artifacts: gs://{CONFIG['bucket']}/")
    elif args.deploy:
        train_path, test_path = step_prepare_data()
        _, model_path = step_train_model(train_path)
        metrics = step_evaluate_model(model_path, test_path)
        step_experiment_tracking()
        step_build()
        url = step_deploy()
        banner("FULL PIPELINE COMPLETE")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  URL:      {url}")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
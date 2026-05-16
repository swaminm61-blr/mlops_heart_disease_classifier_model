import os
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
import joblib

def main():
    
    # 1. Setup Export Directory
    model_dir = "model/artifacts"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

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
    joblib.dump(list(X.columns), os.path.join(model_dir, 'feature_columns.pkl'))

    # 6. SCALING
    scaler = StandardScaler()
    # Fit on train, transform both to prevent data leakage
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 7. MODEL DEVELOPMENT
    candidate_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    }

    # 8. TRAINING & EVALUATION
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
    # --- 8a. Tuning Logistic Regression ---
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


    # --- 8b. Tuning Random Forest ---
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

    
    # 9. Model Selection based on CV Accuracy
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

    # 10. Final Training of the Winner
    print(f"\nWINNER: {best_model_name} with {best_score:.4f} accuracy.")
    best_model_obj.fit(X_train_scaled, y_train)

    # 11. Save the Winner and its dependencies
    joblib.dump(best_model_obj, os.path.join(model_dir, 'heart_disease_model.pkl'))
    joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
    print(f"The best model has been saved to '{model_dir}/heart_disease_model.pkl'")

    print(f"All model components exported successfully to the '{model_dir}' folder:")
    print("- heart_disease_model.pkl")
    print("- scaler.pkl (Use this to scale new inputs)")
    print("- feature_columns.pkl (Use this to ensure input features match)")


if __name__ == "__main__":
    main()
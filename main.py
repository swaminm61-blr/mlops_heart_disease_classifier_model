
'''
Task1: Data Acquisition & Exploratory Data Analysis (EDA)
'''
import pandas as pd
import io
import requests
import os



# Load the dataset into a pandas DataFrame.
def load_heart_disease_dataset():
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

    # Rename 'num' column to 'heart_disease'
    df.rename(columns={'num': 'heart_disease'}, inplace=True)

    print("\nCleveland Heart diseases dataset loaded successfully.")
    df.to_csv("cleveland_heart_disease.csv", index=False)
    print(f"\nDataset saved to: cleveland_heart_disease.csv")

    # Basic dataset summary before preprocessing
    print("\nDataset Summary before preprocessing:")
    print("-" * 40)
    print(f"Samples : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")
    print(f"Features: {list(df.columns[:-1])}")
    print(f"Classes : {df['heart_disease'].unique().tolist()}")

    print("\nStatistical Summary:\n")
    print(df.describe())

    print("\nClass Distribution:\n")
    print(df["heart_disease"].value_counts())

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

    print("\nEDA Complete. All plots are available in the 'eda_plots' folder.")

    pass



# Main execution
if __name__ == "__main__":
    print("=" * 80)
    print ("Task1: UCI ML Cleveland Heart Disease Dataset Acquisition and EDA")
    print("=" * 80)


    # Downloading dataset
    print("\n" + "=" * 74)
    print("STEP 1: Downloading Cleveland Heart diseases dataset from UCI ML Repo...")
    print("=" * 74)
    df = load_heart_disease_dataset()
    print("\nSTEP 1: Completed.\n")

    # Data Cleaning and Preprocessing
    print("\n" + "=" * 50)
    print("STEP 2: Cleaning and preprocessing the dataset...")
    print("=" * 50)
    processed_df = clean_and_preprocess_data(df)
    print("\nSTEP 2: Completed.\n")

    # Exploratory Data Analysis (EDA)
    print("\n" + "=" * 50)
    print("STEP 3: Exploratory Data Analysis (EDA)...")
    print("=" * 50)
    perform_eda(processed_df)
    print("\nSTEP 3: Completed.\n")

    



    
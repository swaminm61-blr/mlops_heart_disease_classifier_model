'''
    Download the Cleveland Heart Disease dataset from the UCI Machine Learning 
    Repository and load it into a pandas DataFrame.
'''
import pandas as pd
import io
import requests

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
# Define the column names based on the dataset documentation
columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", 
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
    ]
# Download the dataset
response = requests.get(url) 
if response.status_code == 200:
    # Load into DataFrame
    df = pd.read_csv(io.StringIO(response.text), names=columns, na_values="?")

if df is None:
    print("Failed to download dataset.")
    exit(1)

print("\nCleveland Heart diseases dataset downloaded successfully.")
df.to_csv("cleveland_heart_disease.csv", index=False)
print(f"\nDataset saved to: cleveland_heart_disease.csv")
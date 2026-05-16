from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model artifacts
model = joblib.load('model/artifacts/heart_disease_model.pkl')
scaler = joblib.load('model/artifacts/scaler.pkl')
model_columns = joblib.load('model/artifacts/feature_columns.pkl')

@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    if request.method == 'POST':
        try:
            # Extract data from form
            form_data = request.form.to_dict()
            
            # Convert numeric strings to float/int
            processed_data = {k: float(v) for k, v in form_data.items()}
            
            # Prepare DataFrame
            input_df = pd.DataFrame([processed_data])
            
            # 3. Categorical list (must match training exactly)
            cat_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
            
            # 4. One-Hot Encoding - Ensure the values are floats so dummies become 'cp_2.0' not 'cp_2'
            for col in cat_features:
                input_df[col] = input_df[col].astype(float)
                
            input_df_encoded = pd.get_dummies(input_df, columns=cat_features)
            
            # Fills missing ones with 0
            input_df_final = input_df_encoded.reindex(columns=model_columns, fill_value=0)
            
            # 6. Scale and Predict
            scaled_input = scaler.transform(input_df_final)
            prediction = model.predict(scaled_input)[0]
            probability = model.predict_proba(scaled_input)[0][1]
            
            result = {
                'status': 'High Risk' if prediction == 1 else 'Low Risk',
                'probability': f"{probability:.2%}",
                'class': 'danger' if prediction == 1 else 'success'
            }
        except Exception as e:
            result = {'status': 'Error', 'probability': str(e), 'class': 'warning'}

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
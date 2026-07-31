import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# File path for serialized Scikit-Learn pipeline
MODEL_PATH = 'model.pkl'

def load_or_train_model():
    """
    Loads trained 'model.pkl' pipeline. If the model file is not present,
    automatically invokes train_model.py to build and save it.
    """
    if not os.path.exists(MODEL_PATH):
        print(f"'{MODEL_PATH}' not found. Training model pipeline first...")
        from train_model import train_and_evaluate
        train_and_evaluate()
    
    print(f"Loading ML pipeline from '{MODEL_PATH}'...")
    return joblib.load(MODEL_PATH)

def format_indian_currency(number):
    """
    Formats a float/int to Indian Rupee currency standard (e.g., ₹12,34,567.00).
    """
    s, *d = f"{number:.2f}".split('.')
    if len(s) > 3:
        last3 = s[-3:]
        rest = s[:-3]
        # Group digits in pairs of two for thousands, lakhs, crores
        groups = [rest[max(0, i-2):i] for i in range(len(rest), 0, -2)][::-1]
        formatted_str = ",".join(groups) + "," + last3
    else:
        formatted_str = s
    
    return f"₹{formatted_str}.{d[0]}"

# Load pipeline at startup
model = load_or_train_model()

@app.route('/', methods=['GET'])
def index():
    """
    Renders the homepage form with empty default inputs.
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Processes form inputs, constructs feature DataFrame, generates price prediction,
    formats currency output, and returns updated page preserving user inputs.
    """
    try:
        # Extract and sanitize form input values
        sqft = float(request.form.get('SqFt', 0))
        bedrooms = int(request.form.get('Bedrooms', 0))
        bathrooms = float(request.form.get('Bathrooms', 0))
        age_years = float(request.form.get('AgeYears', 0))
        neighborhood = request.form.get('Neighborhood', 'Suburbs')

        # Create pandas DataFrame matching original training columns
        input_data = pd.DataFrame([{
            'SqFt': sqft,
            'Bedrooms': bedrooms,
            'Bathrooms': bathrooms,
            'AgeYears': age_years,
            'Neighborhood': neighborhood
        }])

        # Perform ML prediction using fitted pipeline
        raw_prediction = model.predict(input_data)[0]
        
        # Ensure prediction is non-negative and format as Indian Rupee (₹)
        predicted_price = max(0.0, float(raw_prediction))
        formatted_price = format_indian_currency(predicted_price)

        # Preserve user form inputs for display
        form_data = {
            'SqFt': sqft,
            'Bedrooms': bedrooms,
            'Bathrooms': bathrooms,
            'AgeYears': age_years,
            'Neighborhood': neighborhood
        }

        return render_template('index.html', prediction_text=formatted_price, form_data=form_data)

    except Exception as e:
        error_msg = f"Unable to process prediction: {str(e)}"
        return render_template('index.html', error_text=error_msg)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 3000))
    print(f"Starting Flask application server on port {port}...")
    app.run(host='0.0.0.0', port=port, debug=True)
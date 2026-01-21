"""
Titanic Survival Prediction Web Application
Author: [Your Name]
Matric No: [Your Matric Number]
Framework: Flask
"""

from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# ============================================
# LOAD MODEL AND ENCODERS
# ============================================
try:
    model = joblib.load('model/titanic_survival_model.pkl')
    le_sex = joblib.load('model/label_encoder_sex.pkl')
    le_embarked = joblib.load('model/label_encoder_embarked.pkl')
    print("✓ Model and encoders loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    le_sex = None
    le_embarked = None

# ============================================
# ROUTES
# ============================================

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                'error': 'Model not loaded. Please ensure model files are in the model/ directory.'
            }), 500
        
        # Get input data from JSON request
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['pclass', 'sex', 'age', 'fare', 'embarked']
        for field in required_fields:
            if field not in data or data[field] == '':
                return jsonify({
                    'error': f'Missing required field: {field}'
                }), 400
        
        # Extract and convert input data
        pclass = int(data['pclass'])
        sex = data['sex'].lower()
        age = float(data['age'])
        fare = float(data['fare'])
        embarked = data['embarked'].upper()
        
        # Validate input ranges
        if pclass not in [1, 2, 3]:
            return jsonify({'error': 'Pclass must be 1, 2, or 3'}), 400
        
        if sex not in ['male', 'female']:
            return jsonify({'error': 'Sex must be male or female'}), 400
        
        if age < 0 or age > 120:
            return jsonify({'error': 'Age must be between 0 and 120'}), 400
        
        if fare < 0:
            return jsonify({'error': 'Fare must be positive'}), 400
        
        if embarked not in ['C', 'Q', 'S']:
            return jsonify({'error': 'Embarked must be C, Q, or S'}), 400
        
        # Encode categorical variables
        sex_encoded = le_sex.transform([sex])[0]
        embarked_encoded = le_embarked.transform([embarked])[0]
        
        # Create input dataframe
        input_data = pd.DataFrame({
            'Pclass': [pclass],
            'Sex': [sex_encoded],
            'Age': [age],
            'Fare': [fare],
            'Embarked': [embarked_encoded]
        })
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]
        
        # Prepare response
        result = {
            'prediction': 'Survived' if prediction == 1 else 'Did Not Survive',
            'survived': int(prediction),
            'probability': float(probability[prediction]),
            'probability_formatted': f"{probability[prediction]:.2%}",
            'details': {
                'pclass': pclass,
                'sex': sex,
                'age': age,
                'fare': fare,
                'embarked': embarked
            }
        }
        
        return jsonify(result)
    
    except ValueError as e:
        return jsonify({'error': f'Invalid input value: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })

# ============================================
# RUN APPLICATION
# ============================================

if __name__ == '__main__':
    # Create model directory if it doesn't exist
    if not os.path.exists('model'):
        os.makedirs('model')
    
    # Run the Flask app
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
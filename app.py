from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load model and metadata with error handling
model = feature_names = target_names = None

try:
    if os.path.exists('iris_logistic_regression.pkl'):
        with open('iris_logistic_regression.pkl', 'rb') as f:
            model = pickle.load(f)
    if os.path.exists('feature_names.pkl'):
        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
            # Convert numpy arrays to lists
            if hasattr(feature_names, '__len__') and len(feature_names) > 0:
                feature_names = feature_names.tolist()
    if os.path.exists('target_names.pkl'):
        with open('target_names.pkl', 'rb') as f:
            target_names = pickle.load(f)
            # Convert numpy arrays to lists
            if hasattr(target_names, '__len__') and len(target_names) > 0:
                target_names = target_names.tolist()
except Exception as e:
    print(f"Error loading model files: {e}")
    feature_names = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    target_names = ['setosa', 'versicolor', 'virginica']

@app.route('/')
def home():
    # Safe handling for template variables
    safe_features = feature_names[:] if feature_names else []
    safe_targets = target_names[:] if target_names else []
    
    return render_template(
        'predict.html',
        feature_names=safe_features,
        target_names=safe_targets
    )

# Rest of your predict endpoint remains the same...
@app.route('/api/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
            
        features = data.get('features')
        if not features or len(features) != 4:
            return jsonify({'error': 'Expected exactly 4 features'}), 400

        features_array = np.array([features], dtype=np.float64)

        prediction = model.predict(features_array)
        prediction_index = int(prediction[0])
        predicted_class = target_names[prediction_index] if target_names else f'Class {prediction_index}'

        prob_dict = None
        try:
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(features_array)[0]
                prob_dict = {
                    target_names[i]: float(probabilities[i])
                    for i in range(len(target_names))
                }
        except:
            pass

        return jsonify({
            'prediction': predicted_class,
            'prediction_index': prediction_index,
            'input_features': {
                feature_names[i]: float(features[i])
                for i in range(len(features))
            },
            'probabilities': prob_dict
        })

    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

if __name__ == '__main__':
    print("Starting Flask app...")
    print(f"Model loaded: {model is not None}")
    print(f"Features: {getattr(feature_names, 'tolist', lambda: feature_names)()}")
    print(f"Targets: {getattr(target_names, 'tolist', lambda: target_names)()}")
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)

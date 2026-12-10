from flask import Flask, render_template, request, jsonify
import cv2
import tensorflow as tf
import numpy as np
import json
import io

app = Flask(__name__)

# --- Global Variables ---
current_model = None
model_name = "Custom CNN"
labels = {}
img_size = (64, 64)

# --- Load Default Model & Labels ---
try:
    with open('class_labels.json', 'r') as f:
        labels_raw = json.load(f)
        labels = {int(k): v for k, v in labels_raw.items()}
    print("Labels loaded.")

    current_model = tf.keras.models.load_model('SignLanguage_CNN_Model.keras')
    print("Default CNN Model loaded.")
except Exception as e:
    print(f"Error loading files: {e}")

# --- Routes ---

@app.route('/')
def index():
    return render_template('index.html', current_model=model_name)

@app.route('/change_model', methods=['POST'])
def change_model():
    global current_model, model_name
    req_data = request.get_json()
    selection = req_data['model']

    try:
        if selection == "CNN":
            current_model = tf.keras.models.load_model('SignLanguage_CNN_Model.keras')
            model_name = "Custom CNN"
        elif selection == "MobileNet":
            current_model = tf.keras.models.load_model('SignLanguage_MobileNet_Model.keras')
            model_name = "MobileNetV2"
        
        return jsonify({'status': 'success', 'model_name': model_name})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/predict', methods=['POST'])
def predict():
    global current_model
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})

    try:
        # 1. Read Image from RAM
        in_memory_file = io.BytesIO(file.read())
        file_bytes = np.asarray(bytearray(in_memory_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'error': 'Invalid image format'})

        # 2. Preprocess (Resize -> RGB -> Normalize)
        # We assume the uploaded image is the hand itself.
        img_resized = cv2.resize(img, img_size)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_normalized = img_rgb / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)

        # 3. Predict
        preds = current_model.predict(img_batch, verbose=0)
        idx = np.argmax(preds)
        confidence = float(np.max(preds) * 100)
        label = labels.get(idx, "Unknown")

        return jsonify({
            'label': label,
            'confidence': f"{confidence:.2f}%",
            'success': True
        })

    except Exception as e:
        return jsonify({'error': str(e), 'success': False})

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
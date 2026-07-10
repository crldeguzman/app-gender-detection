import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from flask import Flask, request, jsonify, abort
from flask_cors import CORS
import io
from PIL import Image

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_PATH = "backend/age_gender_model.keras"
MODEL_INPUT_SIZE = (128, 128)
class FaceDetectorConfig:
    HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    CONFIDENCE_THRESHOLD = 0.5

# ============================================================================
# FACE DETECTOR CLASS
# ============================================================================

class FaceDetector:
    def __init__(self, config):
        self.config = config
        self.detector = cv2.CascadeClassifier(self.config.HAAR_CASCADE_PATH)
        if self.detector.empty():
            raise ValueError("Failed to load Haar Cascade classifier")

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        return faces

# ============================================================================
# PREDICTION HELPERS
# ============================================================================

def preprocess_face(face_img, target_size):
    face_img = cv2.resize(face_img, target_size)
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = face_img / 255.0
    face_img = np.expand_dims(face_img, axis=0)
    return face_img

def load_image_from_bytes(image_bytes):
    pil_image = Image.open(io.BytesIO(image_bytes))
    frame = np.array(pil_image)
    if frame.shape[2] == 4: # Handle RGBA
        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    else:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return frame

# ============================================================================
# LOAD MODEL & FACE DETECTOR
# ============================================================================

def load_model_and_detector():
    """Load models into memory"""
    global model, face_detector, MODEL_INPUT_SIZE
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        
    print(f"Loading model from '{MODEL_PATH}'...")
    try:
        model = keras.models.load_model(MODEL_PATH, compile=False)
        model.compile(
            optimizer='adam',
            loss={'gender_output': 'binary_crossentropy', 'age_output': 'mae'}
        )
        
        # Auto-detect input size
        model_input_shape = model.input_shape
        if isinstance(model_input_shape, list):
             model_input_shape = model_input_shape[0]
             
        if len(model_input_shape) == 4:
            detected_size = (model_input_shape[1], model_input_shape[2])
            if detected_size != (None, None):
                MODEL_INPUT_SIZE = detected_size
                print(f"Successfully detected model input size: {MODEL_INPUT_SIZE}")
        
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise
    
    # Load face detector
    try:
        config = FaceDetectorConfig()
        face_detector = FaceDetector(config)
        print("Face detector loaded successfully!")
    except Exception as e:
        print(f"Error loading face detector: {e}")
        raise

# --- Initialize models on startup ---
model = None
face_detector = None
load_model_and_detector()

# ============================================================================
# FLASK APP
# ============================================================================

app = Flask(__name__)

# --- CORS Middleware ---
CORS(app, resources={r"/predict": {"origins": "http://localhost:3000"}})


# --- Prediction Endpoint ---
@app.route("/predict", methods=["POST"])
def predict():
    global model, face_detector, MODEL_INPUT_SIZE
    
    if not model or not face_detector:
        abort(503, "Model or face detector not loaded")

    # 1. Check if a file was sent
    if 'file' not in request.files:
        abort(400, "No 'file' part in the request")
        
    file = request.files['file']
    
    if file.filename == '':
        abort(400, "No file selected")
        
    # 2. Read image file from the request
    image_bytes = file.read()
    
    # 3. Convert bytes to OpenCV frame
    try:
        frame = load_image_from_bytes(image_bytes)
        frame_h, frame_w = frame.shape[:2]
    except Exception as e:
        abort(400, f"Invalid image file: {e}")

    # 4. Detect faces
    faces = face_detector.detect_faces(frame)
    
    predictions = []
    
    if len(faces) == 0:
        return jsonify({"predictions": [], "frame_size": [frame_w, frame_h]})

    # 5. Process each detected face
    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]
        
        if face_img.size == 0:
            continue
            
        # 6. Preprocess face
        face_input = preprocess_face(face_img, MODEL_INPUT_SIZE)
        
        # 7. Predict
        try:
            gender_pred, age_pred = model.predict(face_input, verbose=0)
            
            gender_prob = gender_pred[0][0]
            age = int(age_pred[0][0])
            
            gender_label = "Female" if gender_prob > 0.5 else "Male"
            gender_confidence = gender_prob if gender_label == "Female" else 1 - gender_prob
            
            predictions.append({
                "box": [int(x), int(y), int(w), int(h)],
                "gender": gender_label,
                "age": age,
                "confidence": float(gender_confidence)
            })
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            continue

    # 8. Return results as JSON
    return jsonify({"predictions": predictions, "frame_size": [frame_w, frame_h]})

# --- Main entry point to run the app ---
if __name__ == "__main__":
    print("Starting Flask backend server...")
    app.run(host="127.0.0.1", port=5000, debug=True)
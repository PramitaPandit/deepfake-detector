from flask import Flask, render_template, request, redirect, url_for, flash
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.secret_key = "secret_key"  # Required for flashing messages

# Define paths
UPLOAD_FOLDER = './uploads'
MODEL_PATH_CNN = './cnn_model.h5'  # Path to the pre-trained CNN model
MODEL_PATH_HYBRID = './hybrid_model.h5'  # Path to the hybrid model

# Ensure the upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the trained models
print("Loading models...")
cnn_model = load_model(MODEL_PATH_CNN)
hybrid_model = load_model(MODEL_PATH_HYBRID)
print("Models loaded.")

# Function to predict using the hybrid model
def predict_on_video(video_path, sequence_length=10):
    """
    Predict whether a video is real or fake using the hybrid model.

    Args:
        video_path (str): Path to the uploaded video file.
        sequence_length (int): Number of frames per sequence.

    Returns:
        tuple: (str: "Real" or "Fake", float: confidence score)
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (224, 224))  # Resize to CNN input size
        frame = frame / 255.0  # Normalize pixel values
        frames.append(frame)
    cap.release()

    if len(frames) < sequence_length:
        return "Error: Not enough frames in the video for prediction.", 0.0

    frames = np.array(frames)  # Convert frames to NumPy array

    # Extract CNN features
    cnn_features = cnn_model.predict(frames, batch_size=32)

    # Create sequences for the LSTM
    sequences = []
    for i in range(0, len(cnn_features) - sequence_length + 1, sequence_length):
        sequences.append(cnn_features[i:i + sequence_length])
    sequences = np.array(sequences)

    # Predict using the hybrid model
    predictions = hybrid_model.predict(sequences)
    avg_prediction = np.mean(predictions, axis=0)
    predicted_class = np.argmax(avg_prediction)
    confidence = avg_prediction[predicted_class] * 100

    result = "Fake" if predicted_class == 1 else "Real"
    return result, confidence


@app.route('/', methods=['GET'])
def index():
    # When the page is loaded initially or refreshed, no results are passed
    return render_template('index.html', result=None, confidence=None, refresh=False)


@app.route('/predict', methods=['POST'])
def predict():
    if 'video' not in request.files:
        flash("No video uploaded. Please upload a video for prediction.")
        return redirect(url_for('index'))

    video = request.files['video']

    if video.filename == '':
        flash("No file selected. Please choose a video file.")
        return redirect(url_for('index'))

    if video:
        video_path = os.path.join(UPLOAD_FOLDER, video.filename)
        video.save(video_path)

        try:
        # Run prediction
            result, confidence = predict_on_video(video_path)
            print(f"Prediction: {result}, Confidence: {confidence}%")  # Debugging
        finally:
        # Always remove the uploaded file after prediction
            if os.path.exists(video_path):
                os.remove(video_path)


        # Render the result with refresh option enabled
        return render_template(
            'index.html',
            result=result,
            confidence=round(confidence, 2),
            refresh=True
        )


if __name__ == '__main__':
    app.run(debug=True)

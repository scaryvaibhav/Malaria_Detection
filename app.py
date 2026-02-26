# Suppress TensorFlow warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from flask import Flask, request, jsonify, render_template_string
import numpy as np
from PIL import Image
import tensorflow as tf
from datetime import datetime

# Initialize Flask
app = Flask(__name__)

MODEL_PATH = "malaria_model.h5"

# Load Model
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    print("Model loading error:", e)
    model = None


# Image preprocessing
def prepare_image(image_file):
    img = Image.open(image_file).convert("RGB")
    img = img.resize((64, 64))
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)


@app.route("/", methods=["GET", "POST"])
def home():
    result_html = ""

    if request.method == "POST":
        file = request.files.get("file")
        if file and file.filename:
            img = prepare_image(file)
            pred = model.predict(img, verbose=0)[0][0]

            if pred > 0.5:
                label = "Uninfected"
                confidence = pred * 100
            else:
                label = "Parasitized"
                confidence = (1 - pred) * 100

            result_html = f"""
            <div class="result-card">
                <p><b>Prediction:</b> {label}</p>
                <p><b>Confidence:</b> {confidence:.2f}%</p>
                <p><b>Raw Probability:</b> {pred:.4f}</p>
                <p class="time">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            """

    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI Malaria Detection</title>

<link rel="stylesheet"
href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css">

<style>
* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    min-height: 100vh;
    background: linear-gradient(135deg, #dbeafe, #bfdbfe);
    font-family: 'Segoe UI', sans-serif;
    display: flex;
    justify-content: center;
    padding: 1.5rem;
}}

.card {{
    background: white;
    width: 100%;
    max-width: 460px;
    padding: 2rem;
    border-radius: 24px;
    box-shadow: 0 20px 40px rgba(0,0,0,0.2);
    transition: transform 0.25s ease;
}}

.card:hover {{
    transform: translateY(-2px);
}}

.header {{
    text-align: center;
    margin-bottom: 1.5rem;
}}

.header i {{
    font-size: 3rem;
    color: #1e40af;
}}

.header h1 {{
    margin: .6rem 0 .2rem;
}}

.status {{
    display: inline-block;
    background: {'#dcfce7' if model else '#fee2e2'};
    color: {'#166534' if model else '#991b1b'};
    padding: .4rem 1rem;
    border-radius: 999px;
    font-size: .85rem;
    margin-bottom: 1.5rem;
}}

.upload-container {{
    display: flex;
    flex-direction: column;
    gap: 1rem;
}}

.drop-zone {{
    border: 2px dashed #2563eb;
    border-radius: 20px;
    padding: 2rem 1rem;
    text-align: center;
    cursor: pointer;
    background: #ffffff;
    transition:
        transform 0.18s ease,
        box-shadow 0.18s ease,
        background 0.18s ease;
}}

.drop-zone:hover {{
    background: #eff6ff;
    transform: scale(1.02);
    box-shadow: 0 18px 32px rgba(37,99,235,0.25);
}}

.drop-zone i {{
    font-size: 2.6rem;
    color: #2563eb;
}}

.file-name {{
    font-size: .9rem;
    color: #334155;
}}

input[type=file] {{
    display: none;
}}

button {{
    background: linear-gradient(135deg, #1e40af, #1e3a8a);
    color: white;
    border: none;
    padding: 1rem;
    border-radius: 999px;
    font-size: 1.1rem;
    cursor: pointer;
    transition:
        transform 0.18s ease,
        box-shadow 0.18s ease,
        opacity 0.18s ease;
}}

button:hover {{
    transform: scale(1.015);
    box-shadow: 0 14px 28px rgba(30,64,175,0.35);
    opacity: 0.95;
}}

.result-card {{
    margin-top: 1.8rem;
    background: #f8fafc;
    border-radius: 16px;
    padding: 1.2rem;
}}

.result-card p {{
    margin: .4rem 0;
}}

.time {{
    font-size: .8rem;
    color: #64748b;
    margin-top: .6rem;
}}

@media (max-height: 700px) {{
    body {{
        align-items: flex-start;
    }}
}}
</style>
</head>

<body>
<div class="card">

    <div class="header">
        <i class="fas fa-microscope"></i>
        <h1>AI Malaria Detection</h1>
        <p>Upload a cell image</p>
        <div class="status">{'Model Active' if model else 'Model Not Loaded'}</div>
    </div>

    <form method="POST" enctype="multipart/form-data">
        <div class="upload-container">
            <label class="drop-zone" for="fileInput">
                <i class="fas fa-cloud-upload-alt"></i>
                <p>Click or Drag Image</p>
                <div class="file-name" id="fileName">JPEG / PNG (64×64)</div>
            </label>
            <input type="file" id="fileInput" name="file" accept="image/*" required>
            <button type="submit">Analyze Now</button>
        </div>
    </form>

    {result_html}

</div>

<script>
const input = document.getElementById("fileInput");
const nameBox = document.getElementById("fileName");

input.addEventListener("change", () => {{
    nameBox.textContent = input.files[0]?.name || "JPEG / PNG (64×64)";
}});
</script>

</body>
</html>
"""
    return render_template_string(html)


if __name__ == "__main__":
    print("Server running at http://127.0.0.1:5000")
    app.run(debug=True)
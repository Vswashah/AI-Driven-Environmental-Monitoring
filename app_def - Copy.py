from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load your pre-trained model
model = tf.keras.models.load_model('C:\\Users\\DELL\\OneDrive\\Desktop\\project\\project\\deforestation_def.h5')


# Function to decode and preprocess the image
def decode_image(image_bytes, image_size=(128, 128)):
    image = Image.open(io.BytesIO(image_bytes))
    image = image.resize(image_size)
    image = np.array(image) / 255.0  # Normalize to [0,1]
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

# Function to save the predicted mask image
def save_predicted_mask(prediction, image_name):
    binary_mask = (prediction[0] >= 0.5).astype(np.float32)

    plt.imshow(binary_mask, cmap='gray')
    mask_path = f"static/{image_name}_predicted_mask.png"
    plt.axis('off')
    plt.savefig(mask_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    return mask_path

# Function to save the original image
def save_original_image(image_bytes, image_name):
    image = Image.open(io.BytesIO(image_bytes))
    image_path = f"static/{image_name}_original.png"
    image.save(image_path)
    return image_path

# Route for the home page
@app.route('/')
def home():
    return render_template('index_def.html')

# Route for making predictions
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({"error": "No selected file"})

    if file:
        # Read the image and preprocess it
        img_bytes = file.read()
        img = decode_image(img_bytes)

        # Save the original image
        original_image_path = save_original_image(img_bytes, "original")

        # Make the prediction
        prediction = model.predict(img)

        # Calculate deforestation probability
        deforestation_probability = np.mean(prediction)

        # Convert the predicted mask to binary
        binary_mask = (prediction >= 0.5).astype(int)

        # Calculate the forest cover percentage
        forest_pixels = np.sum(binary_mask)
        total_pixels = binary_mask.size
        forest_cover_percentage = (forest_pixels / total_pixels) * 100

        # Save the predicted mask image
        mask_path = save_predicted_mask(prediction, "predicted")

        # Redirect to result page with data
        return render_template('result_def.html', 
                               deforestation_probability=f"{deforestation_probability:.2f}",
                               forest_cover_percentage=f"{forest_cover_percentage:.2f}",
                               original_image=original_image_path,
                               mask_image=mask_path)

if __name__ == '__main__':
    # Ensure the static directory exists for saving images
    if not os.path.exists('static'):
        os.makedirs('static')

    app.run(debug=True)
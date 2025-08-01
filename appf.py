import requests
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, jsonify
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import os
import io
import matplotlib.pyplot as plt
import base64

app = Flask(__name__)
base_dir = os.path.dirname(os.path.abspath(__file__))

# Load models
aqi_model = joblib.load("C:\\Users\\DELL\\OneDrive\\Desktop\\project\\project\\aqi_model.pkl")
wqi_model = joblib.load("C:\\Users\\DELL\\OneDrive\\Desktop\\project\\project\\svm.pkl")
water_quality_model = joblib.load("C:\\Users\\DELL\\OneDrive\\Desktop\\project\\project\\svm.pkl")
  # Water quality model (app1.py)
model = tf.keras.models.load_model("C:\\Users\\DELL\\OneDrive\\Desktop\\project\\project\\deforestation_def.h5")


# Load data
csv_path = os.path.join(base_dir, "water_potability.csv")

wqi_data = pd.read_csv(csv_path)  # Water quality data
air_quality_path = os.path.join(base_dir, "clean_data.csv")
df = pd.read_csv(air_quality_path) # Air quality data
df['City'] = df['City'].str.strip().str.title()  # Standardize city names
city_names = df['City'].unique()

# API for AQI data
API_KEY = '85464607a6a195b33d858a2b7bcda284'
BASE_URL = 'https://api.openweathermap.org/data/2.5/air_pollution/history'

@app.route('/')
def index():
    return render_template('indexf.html')  # Main dashboard
# Define route for the About Us page
@app.route('/about')
def about():
    return render_template('about_us.html')

# Define route for the Login page
@app.route('/login')
def login():
    return render_template('login.html')

# Define route for the Signup page
@app.route('/signup')
def signup():
    return render_template('signup.html')

# -------------------------------------------------------
# Air Quality Route (AQI)
# -------------------------------------------------------
@app.route('/index')  # Route for AQI
def aqi_dashboard():
    return render_template('index.html')  # AQI dashboard

@app.route('/weather', methods=['POST'])
# def get_weather():
#     city = request.form.get('city')
#     if city:
#         response = requests.get(BASE_URL, params={
#             'q': city,
#             'appid': API_KEY,
#             'units': 'metric'  # Use 'imperial' for Fahrenheit
#         })
#         data = response.json()
        
#         if data['cod'] == 200:
#             weather_data = {
#                 'city': data['name'],
#                 'temperature': data['main']['temp'],
#                 'description': data['weather'][0]['description'],
#                 'humidity': data['main']['humidity'],
#                 'wind_speed': data['wind']['speed']
#             }
#         else:
#             weather_data = {'error': 'City not found'}
#     else:
#         weather_data = {'error': 'Please enter a city'}

#     return render_template('indexF.html', weather_data=weather_data)

# Clean and convert relevant columns to numeric
@app.route('/weather', methods=['POST'])
def get_weather():
    city = request.form.get('city')
    selected_date = request.form.get('date')  # Get the selected date

    if city:
        city = city.strip().title()

        if city in city_names:
            # Fetch latitude and longitude for the city
            geo_response = requests.get(f'http://api.openweathermap.org/geo/1.0/direct', params={
                'q': city,
                'limit': 1,
                'appid': API_KEY
            })
            geo_data = geo_response.json()

            if len(geo_data) > 0:
                lat = geo_data[0]['lat']
                lon = geo_data[0]['lon']

                # Fetch AQI data for the city for the selected date
                try:
                    timestamp = int(pd.Timestamp(selected_date).timestamp())  # Convert date to UNIX timestamp
                    aqi_response = requests.get(BASE_URL, params={
                        'lat': lat,
                        'lon': lon,
                        'start': timestamp,
                        'end': timestamp + 86400,  # End of the selected day
                        'appid': API_KEY
                    })
                    data = aqi_response.json()

                    if 'list' in data and len(data['list']) > 0:
                        aqi_data = data['list'][0]
                        pollutants = aqi_data['components']
                        aqi_value = aqi_data['main']['aqi']

                        # Determine AQI status
                        if aqi_value == 1:
                            aqi_status = 'Good'
                            aqi_color = 'green'
                        elif aqi_value == 2:
                            aqi_status = 'Fair'
                            aqi_color = 'yellow'
                        elif aqi_value == 3:
                            aqi_status = 'Moderate'
                            aqi_color = 'orange'
                        elif aqi_value == 4:
                            aqi_status = 'Poor'
                            aqi_color = 'red'
                        else:
                            aqi_status = 'Very Poor'
                            aqi_color = 'purple'

                        weather_data = {
                            'city': city,
                            'aqi': aqi_value,
                            'aqi_status': aqi_status,
                            'aqi_color': aqi_color,
                            'co': pollutants['co'],
                            'no': pollutants['no'],
                            'no2': pollutants['no2'],
                            'o3': pollutants['o3'],
                            'so2': pollutants['so2'],
                            'pm2_5': pollutants['pm2_5'],
                            'pm10': pollutants['pm10'],
                            'date': selected_date
                        }
                    else:
                        weather_data = {'error': f"No AQI data available for {city} on {selected_date}.", 'popup_error': True}
                except Exception as e:
                    weather_data = {'error': 'Invalid date format.', 'popup_error': True}
            else:
                weather_data = {'error': 'City coordinates not found.'}
        else:
            weather_data = {'error': f"City '{city}' not in the dataset or invalid entry.", 'popup_error': True}
    else:
        weather_data = {'error': 'City parameter is missing from the request.'}

    return render_template('index.html', weather_data=weather_data)


# -------------------------------------------------------
# Water Quality Route (WQI)
# -------------------------------------------------------
@app.route('/index1')  # Route for WQI
def wqi_dashboard():
    return render_template('index1.html')  # WQI dashboard
@app.route('/predict_waterQ', methods=['POST'])
def predict_waterQ():
    try:
        # Collect input values from the form and handle missing/invalid values
        ph = float(request.form['ph']) if request.form['ph'] else None
        hardness = float(request.form['hardness']) if request.form['hardness'] else None
        solids = float(request.form['solids']) if request.form['solids'] else None
        chloramines = float(request.form['chloramines']) if request.form['chloramines'] else None
        sulfate = float(request.form['sulfate']) if request.form['sulfate'] else None
        conductivity = float(request.form['conductivity']) if request.form['conductivity'] else None
        organic_carbon = float(request.form['organicCarbon']) if request.form['organicCarbon'] else None
        trihalomethanes = float(request.form['trihalomethanes']) if request.form['trihalomethanes'] else None
        turbidity = float(request.form['turbidity']) if request.form['turbidity'] else None

        if None in [ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity]:
            return "Please fill in all fields.", 400

        # Prepare input for prediction
        input_values = [[ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity]]
        prediction = water_quality_model.predict(input_values)
        potability = 'Safe' if prediction[0] == 1 else 'Unsafe'

        # Create bar chart of the input values
        labels = ['pH', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 'Conductivity', 'Organic Carbon', 'Trihalomethanes', 'Turbidity']
        values = [ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity]

        plt.figure(figsize=(12, 8))
        bar_color = 'green' if potability == 'Safe' else 'red'
        plt.bar(labels, values, color=bar_color)
        plt.xlabel('Parameters')
        plt.ylabel('Values')
        plt.title(f'Water Quality Prediction Parameters - {potability}')
        plt.xticks(fontsize=14, rotation=45, ha='right')
        plt.yticks(fontsize=14)

        # Save plot to memory
        img = io.BytesIO()
        plt.savefig(img, format='png')
        img.seek(0)
        graph_url = base64.b64encode(img.getvalue()).decode('utf8')
        plt.close()

        # Render result template with prediction and graph
        return render_template('result.html', prediction=potability, graph_url=graph_url)

    except ValueError:
        return "Invalid input. Please ensure all fields contain valid numbers.", 400

# -------------------------------------------------------
# Deforestation Prediction Route
# -------------------------------------------------------
# Route for deforestation dashboard
# # Function to decode and preprocess the image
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
@app.route('/index_def')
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


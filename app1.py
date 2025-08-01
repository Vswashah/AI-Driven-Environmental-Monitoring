from flask import Flask, render_template, request, jsonify
import matplotlib.pyplot as plt
import io
import base64
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load("C:\\Users\\DELL\\OneDrive\\Desktop\\project\\project\\svm.pkl")


@app.route('/')
def index():
    return render_template('index1.html')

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

        # Check if any field is missing
        if None in [ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity]:
            return "Please fill in all fields.", 400

        # Prepare the input for prediction
        input_values = [[ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity]]

        # Use the model to predict potability
        prediction = model.predict(input_values)
        potability = 'Safe' if prediction[0] == 1 else 'Unsafe'

        # Create a bar chart of the input values
        labels = ['pH', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 'Conductivity', 'Organic Carbon', 'Trihalomethanes', 'Turbidity']
        values = [ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity]

        plt.figure(figsize=(12, 8))

        # Color bars based on potability
        bar_color = 'green' if potability == 'Safe' else 'red'
        plt.bar(labels, values, color=bar_color)

        plt.xlabel('Parameters')
        plt.ylabel('Values')
        plt.title(f'Water Quality Prediction Parameters - {potability}')

        # Customize the appearance of the plot
        plt.xticks(fontsize=14, rotation=45, ha='right')  # Rotate x-axis labels for readability
        plt.yticks(fontsize=14)

        # Save plot to a string in memory
        img = io.BytesIO()
        plt.savefig(img, format='png')
        img.seek(0)
        graph_url = base64.b64encode(img.getvalue()).decode('utf8')
        plt.close()

        # Render result template with prediction and graph
        return render_template('result.html', prediction=potability, graph_url=graph_url)

    except ValueError:
        return "Invalid input. Please ensure all fields contain valid numbers.", 400

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Check if the required parameters are present
    try:
        ph = data['ph']
        hardness = data['hardness']
        solids = data['solids']
        # Get other inputs similarly...

        # Check for missing inputs
        if not all([ph, hardness, solids]):  # Add other fields as necessary
            return jsonify({'error': 'Invalid input. Missing required fields.'}), 400

        # Proceed with prediction logic here...
        input_values = [[ph, hardness, solids]]  # Placeholder example

        prediction = model.predict(input_values)
        quality = 'Safe' if prediction[0] == 1 else 'Unsafe'

        return jsonify({'quality': quality})

    except (KeyError, TypeError):
        return jsonify({'error': 'Missing or invalid parameters'}), 400

if __name__ == '__main__':
    app.run(debug=True)
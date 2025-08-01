import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

# Load the dataset
def load_data(file_path):
    data = pd.read_csv(file_path)
    return data

# Clean and convert relevant columns to numeric
def clean_data(data):
    numeric_columns = ['Temperature (°C)', 'Dissolved O2\n(mg/L)', 'pH', 
                       'Conductivity (μmhos/cm)', 'BOD\n(mg/L)', 
                       'NitrateN + NitriteN (mg/L)', 'Total Coliform (MPN/100ML)']

    for column in numeric_columns:
        # Strip any whitespace and convert to numeric, forcing errors to NaN
        data[column] = pd.to_numeric(data[column].str.strip(), errors='coerce')

    return data

# Helper function to calculate WQI based on different parameters
def calculate_wqi(row):
    # Use the correct column names based on your dataset
    pH = row.get('pH', np.nan)
    DO = row.get('Dissolved O2\n(mg/L)', np.nan)  # Adjusted for the column name
    BOD = row.get('BOD\n(mg/L)', np.nan)  # Adjusted for the column name
    EC = row.get('Conductivity (μmhos/cm)', np.nan)  # Adjusted for the column name
    Nitrate = row.get('NitrateN + NitriteN (mg/L)', np.nan)  # Adjusted for the column name
    Total_Coliform = row.get('Total Coliform (MPN/100ML)', np.nan)  # Adjusted for the column name

    # Sub-index for pH
    if pd.notna(pH):
        if 6.5 <= pH <= 8.5:
            pH_subindex = 100
        elif pH < 6.5:
            pH_subindex = 100 - (6.5 - pH) * 10
        else:
            pH_subindex = 100 - (pH - 8.5) * 10
    else:
        pH_subindex = np.nan

    # Sub-index for Dissolved Oxygen (DO)
    DO_subindex = (DO / 14) * 100 if pd.notna(DO) else np.nan

    # Sub-index for Biochemical Oxygen Demand (BOD)
    BOD_subindex = 100 - (BOD * 10) if pd.notna(BOD) else np.nan

    # Sub-index for Electrical Conductivity (EC)
    EC_subindex = 100 - (EC / 2000 * 100) if pd.notna(EC) else np.nan

    # Sub-index for Nitrate
    Nitrate_subindex = 100 - (Nitrate * 10) if pd.notna(Nitrate) else np.nan

    # Sub-index for Total Coliform
    Total_Coliform_subindex = 100 - (Total_Coliform / 5000 * 100) if pd.notna(Total_Coliform) else np.nan

    # Final WQI calculation (ignoring NaN values)
    subindices = [pH_subindex, DO_subindex, BOD_subindex, EC_subindex, Nitrate_subindex, Total_Coliform_subindex]
    subindices = [x for x in subindices if pd.notna(x)]  # Remove NaN values
    WQI = np.mean(subindices) if subindices else np.nan

    return WQI

# Function to compute WQI for the dataset
def compute_wqi(data):
    data['WQI'] = data.apply(calculate_wqi, axis=1)
    return data

# Preprocess the dataset: handle missing values, scale features, etc.
def preprocess_data(data):
    # Drop rows with any missing values
    data = data.dropna()

    # Features to train on
    features = ['pH', 'Dissolved O2\n(mg/L)', 'BOD\n(mg/L)', 'Conductivity (μmhos/cm)', 'NitrateN + NitriteN (mg/L)', 'Total Coliform (MPN/100ML)']
    
    # Define X (features) and y (target WQI)
    X = data[features]
    y = data['WQI']

    return X, y

# Train a model (RandomForestRegressor) on the dataset
def train_model(X_train, y_train):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

# Function to evaluate the model and calculate RMSE
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    return y_pred, rmse

# Main function to calculate WQI, train the model, and print actual vs predicted values
def main(file_path):
    # Step 1: Load and check the dataset
    data = load_data(file_path)
    
    # Print the column names to debug any missing columns
    print("Columns in the dataset:", data.columns)

    # Step 2: Clean the data
    data = clean_data(data)

    # Step 3: Calculate WQI
    data_with_wqi = compute_wqi(data)

    # Step 4: Preprocess data
    X, y = preprocess_data(data_with_wqi)

    # Step 5: Split the data into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Step 6: Train the model
    model = train_model(X_train, y_train)

    # Step 7: Evaluate the model
    y_pred, rmse = evaluate_model(model, X_test, y_test)

    # Save the model for future use
    joblib.dump(model, 'wqi_model.pkl')

    # Step 8: Print RMSE and actual vs predicted values
    print(f"Root Mean Squared Error (RMSE): {rmse}\n")
    
    print("Actual vs Predicted WQI values:")
    comparison_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
    print(comparison_df)

if __name__ == "__main__":
    file_path = 'water.csv'  # Ensure your CSV file path is correct
    main(file_path)

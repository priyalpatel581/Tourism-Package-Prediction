import streamlit as st
import pandas as pd
import joblib
import json

# Load the trained model, scaler, and feature names
try:
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_names = json.load(open("feature_names.json", "r"))
except FileNotFoundError:
    st.error("Model or scaler files not found. Please ensure 'model.pkl', 'scaler.pkl', and 'feature_names.json' are in the deployment directory.")
    st.stop()

st.title("Tourism Package Purchase Prediction")

st.write("""
Enter the customer details below to predict whether they will purchase the Wellness Tourism Package.
""")

# Create input fields for each feature
# You will need to adjust these based on your actual features and their types
# Example:
age = st.slider("Age", 18, 80, 30)
city_tier = st.selectbox("City Tier", [1, 2, 3])
duration_of_pitch = st.number_input("Duration of Pitch (minutes)", min_value=0.0)
number_of_person_visiting = st.number_input("Number of Persons Visiting", min_value=1)
number_of_followups = st.number_input("Number of Follow-ups", min_value=0)
preferred_property_star = st.selectbox("Preferred Property Star Rating", [1.0, 2.0, 3.0, 4.0, 5.0])
number_of_trips = st.number_input("Number of Trips (average per year)", min_value=0.0)
passport = st.selectbox("Passport", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
pitch_satisfaction_score = st.slider("Pitch Satisfaction Score", 1, 5, 3)
own_car = st.selectbox("Own Car", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
number_of_children_visiting = st.number_input("Number of Children Visiting", min_value=0.0)
monthly_income = st.number_input("Monthly Income", min_value=0.0)

# Categorical features - example using selectbox for a few
typeofcontact = st.selectbox("Type of Contact", ['Self Enquiry', 'Company Invited'])
occupation = st.selectbox("Occupation", ['Salaried', 'Free Lancer', 'Small Business', 'Large Business'])
gender = st.selectbox("Gender", ['Female', 'Male'])
product_pitched = st.selectbox("Product Pitched", ['Deluxe', 'Basic', 'Super Deluxe', 'King', 'Standard'])
marital_status = st.selectbox("Marital Status", ['Single', 'Divorced', 'Married', 'Unmarried'])
designation = st.selectbox("Designation", ['Manager', 'Executive', 'Senior Manager', 'AVP', 'VP'])


if st.button("Predict"):
    # Create a dictionary from the input values
    data = {
        'Age': age,
        'CityTier': city_tier,
        'DurationOfPitch': duration_of_pitch,
        'NumberOfPersonVisiting': number_of_person_visiting,
        'NumberOfFollowups': number_of_followups,
        'PreferredPropertyStar': preferred_property_star,
        'NumberOfTrips': number_of_trips,
        'Passport': passport,
        'PitchSatisfactionScore': pitch_satisfaction_score,
        'OwnCar': own_car,
        'NumberOfChildrenVisiting': number_of_children_visiting,
        'MonthlyIncome': monthly_income,
        'TypeofContact': typeofcontact,
        'Occupation': occupation,
        'Gender': gender,
        'ProductPitched': product_pitched,
        'MaritalStatus': marital_status,
        'Designation': designation,
    }

    # Convert to DataFrame
    input_df = pd.DataFrame([data])

    # Apply feature engineering (matching the notebook)
    input_df['TotalVisitors'] = input_df['NumberOfPersonVisiting'] + input_df['NumberOfChildrenVisiting']
    input_df['IncomePerPerson'] = input_df['MonthlyIncome'] / input_df['TotalVisitors']
    # Handle division by zero if TotalVisitors is 0
    input_df.replace([float('inf'), float('-inf')], 0, inplace=True) # Or use a more appropriate value

    input_df['CityTier_Income'] = input_df['CityTier'] * input_df['MonthlyIncome']

    # Apply one-hot encoding (matching the notebook)
    # Need to ensure all possible categories are present in the columns after encoding
    categorical_cols = ['TypeofContact', 'Occupation', 'Gender', 'ProductPitched', 'MaritalStatus', 'Designation']
    input_df_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)

    # Reindex the input DataFrame to match the training data columns, filling missing with 0
    # This is crucial to handle unseen categories in the input compared to training data
    input_df_encoded = input_df_encoded.reindex(columns=feature_names, fill_value=0)

    # Apply scaling (matching the notebook)
    numerical_cols_for_scaling = input_df_encoded.select_dtypes(include=['float64', 'int64']).columns
    # Ensure 'TotalVisitors', 'IncomePerPerson', and 'CityTier_Income' are included if they are numerical
    numerical_cols_for_scaling = [col for col in numerical_cols_for_scaling if col in scaler.feature_names_in_]

    input_df_encoded[numerical_cols_for_scaling] = scaler.transform(input_df_encoded[numerical_cols_for_scaling])


    # Make prediction
    prediction = model.predict(input_df_encoded)
    prediction_proba = model.predict_proba(input_df_encoded)[:, 1]

    if prediction[0] == 1:
        st.success(f"Prediction: The customer is likely to purchase the package (Probability: {prediction_proba[0]:.4f})")
    else:
        st.info(f"Prediction: The customer is unlikely to purchase the package (Probability: {prediction_proba[0]:.4f})")

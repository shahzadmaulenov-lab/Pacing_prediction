import streamlit as st
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# Load the model and scaler
model = joblib.load('pacing_prediction_model.pkl')  # Ensure you have the trained model
scaler = joblib.load('scaler.pkl')  # Ensure you have the fitted scaler from training

# Define prediction function
def predict_pacing_strategy(new_patient_data):
    input_data = np.array([[
        new_patient_data['QRS_Duration'],
        new_patient_data['EF'],
        new_patient_data['LVEDV'],
        new_patient_data['CAD']
    ]])
    input_data_scaled = scaler.transform(input_data)
    prediction = model.predict(input_data_scaled)
    pacing_strategies = {0: 'Classic CRT', 1: 'LBBAP', 2: 'LOT CRT'}
    return pacing_strategies[prediction[0]]

# Streamlit UI
def main():
    st.title("Pacing Strategy Prediction")

    QRS_Duration = st.number_input("QRS Duration (ms):", min_value=0, max_value=300, value=120)
    EF = st.number_input("Ejection Fraction (EF) (%):", min_value=0.0, max_value=100.0, value=35.0)
    LVEDV = st.number_input("Left Ventricular End-Diastolic Volume (LVEDV) (mL):", min_value=50, max_value=500, value=200)
    CAD = st.selectbox("Coronary Artery Disease History:", ['No', 'Yes'])

    CAD = 1 if CAD == 'Yes' else 0

    # Button to trigger prediction
    if st.button("Predict"):
        new_patient_data = {
            'QRS_Duration': QRS_Duration,
            'EF': EF,
            'LVEDV': LVEDV,
            'CAD': CAD
        }

        pacing_strategy = predict_pacing_strategy(new_patient_data)
        st.write(f"The recommended pacing strategy for the patient is: {pacing_strategy}")

if __name__ == "__main__":
    main()
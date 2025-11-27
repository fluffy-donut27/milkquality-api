from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load the trained Random Forest model, scaler, and label encoder
model = joblib.load("rf_milk_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

app = FastAPI()

# Lightweight health check for Render
@app.get("/")
def root():
    return {"status": "ok"}

# Define the expected input structure
class MilkInput(BaseModel):
    pH: float
    Temperature: float
    Taste: int
    Odor: int
    Fat: int
    Turbidity: int
    Colour: float

@app.post("/predict")
def predict_milk_quality(data: MilkInput):
    # Convert input to 2D array in the correct order
    input_array = np.array([[
        data.pH,
        data.Temperature,
        data.Taste,
        data.Odor,
        data.Fat,
        data.Turbidity,
        data.Colour
    ]])
    
    # Scale the input features
    input_scaled = scaler.transform(input_array)
    
    # Predict the grade
    prediction = model.predict(input_scaled)
    
    # Decode the prediction to string (high, medium, low)
    grade = label_encoder.inverse_transform(prediction)[0]
    
    return {"prediction": grade}

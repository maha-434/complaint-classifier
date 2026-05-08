from fastapi import FastAPI
import pickle
from pydantic import BaseModel

# Load the model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI()

# Input format
class Complaint(BaseModel):
    text: str

# Home route
@app.get("/")
def home():
    return {"message": "Complaint Classifier API is running!"}

# Prediction route
@app.post("/predict")
def predict(complaint: Complaint):
    prediction = model.predict([complaint.text])[0]
    proba = model.predict_proba([complaint.text])[0]
    confidence = round(max(proba) * 100, 2)
    return {
        "complaint": complaint.text,
        "category": prediction,
        "confidence": confidence
    }
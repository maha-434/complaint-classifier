# Complaint Category Classifier

## Description
An AI-powered web application that predicts the correct category for citizen complaints.

## Categories
- Water
- Electricity
- Roads
- Sanitation

## Tech Stack
- Python
- Streamlit (Dashboard)
- FastAPI (API)
- Scikit-learn (AI Model)
- Pandas (Data)

## How to Run

### Install dependencies
pip install fastapi uvicorn scikit-learn pandas streamlit

### Train the model
python train.py

### Run the dashboard
streamlit run app.py

### Run the API
uvicorn api:app --reload

## Features
- Complaint classification with confidence score
- Admin correction panel
- Model retraining
- Prediction history export
- Evaluation dashboard
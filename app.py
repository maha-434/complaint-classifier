import streamlit as st
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Load the model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Page title
st.title("Citizen Complaint Category Classifier")

# Tab Layout
tab1, tab2, tab3, tab4 = st.tabs(["Classify", "Admin Correction", "Evaluation", "Retrain"])

# Tab 1: Classify
with tab1:
    st.write("Enter a complaint below and the AI will predict its category!")
    complaint = st.text_area("Enter your complaint here:")

    if st.button("Classify Complaint"):
        if complaint.strip() == "":
            st.warning("Please enter a complaint first!")
        else:
            prediction = model.predict([complaint])[0]
            proba = model.predict_proba([complaint])[0]
            confidence = round(max(proba) * 100, 2)
            st.success("Category: " + prediction)
            st.info("Confidence Score: " + str(confidence) + "%")

            history = pd.DataFrame({
                "complaint": [complaint],
                "predicted_category": [prediction],
                "confidence": [confidence]
            })
            try:
                existing = pd.read_csv("history.csv")
                history = pd.concat([existing, history], ignore_index=True)
            except:
                pass
            history.to_csv("history.csv", index=False)

# Tab 2: Admin Correction
with tab2:
    st.subheader("Admin Correction Panel")
    st.write("If prediction is wrong, correct it here and save!")

    admin_complaint = st.text_area("Enter complaint:")
    correct_category = st.selectbox("Select correct category:",
                                     ["Water", "Electricity", "Roads", "Sanitation"])

    if st.button("Save Correction"):
        if admin_complaint.strip() == "":
            st.warning("Please enter a complaint!")
        else:
            df = pd.read_csv("data.csv")
            new_row = pd.DataFrame({"complaint": [admin_complaint],
                                     "category": [correct_category]})
            df = pd.concat([df, new_row], ignore_index=True)
            df.to_csv("data.csv", index=False)
            st.success("Correction saved! Go to Retrain tab to retrain the model.")

# Tab 3: Evaluation
with tab3:
    st.subheader("Training Data and Evaluation")
    df = pd.read_csv("data.csv")
    st.write("Total training samples: " + str(len(df)))
    st.dataframe(df)
    st.bar_chart(df["category"].value_counts())

    st.subheader("Export Prediction History")
    try:
        history = pd.read_csv("history.csv")
        st.dataframe(history)
        csv = history.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download History as CSV",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )
    except:
        st.info("No prediction history yet. Classify some complaints first!")

# Tab 4: Retrain
with tab4:
    st.subheader("Retrain Model")
    st.write("Click below to retrain the model with updated data!")

    if st.button("Retrain Model"):
        df = pd.read_csv("data.csv")
        X = df["complaint"]
        y = df["category"]

        new_model = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("classifier", MultinomialNB())
        ])
        new_model.fit(X, y)

        with open("model.pkl", "wb") as f:
            pickle.dump(new_model, f)

        preds = new_model.predict(X)
        acc = round(accuracy_score(y, preds) * 100, 2)

        st.success("Model retrained successfully!")
        st.info("Training Accuracy: " + str(acc) + "%")
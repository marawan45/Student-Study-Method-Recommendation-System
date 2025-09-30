# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np

import joblib
import seaborn as sns
import matplotlib.pyplot as plt
preprocessor = joblib.load("student_preprocessor.pkl")
label_encoder = joblib.load("label_encoder.pkl")
model = joblib.load("RandomForest_best_model.pkl")
kmeans = joblib.load("KMeans_student_model.pkl")
df = pd.read_csv("student_study_data.csv")

st.set_page_config(page_title="Student Study Method Predictor", layout="centered")
st.title("📚 Student Study Method Recommendation System")
st.write("Predict the best study method and provide insights based on similar students.")
# Sidebar Inputs
st.sidebar.header("Student Info")
def user_input_features():
    grade_level = st.sidebar.selectbox("Grade Level", df["Grade_Level"].unique())
    learning_style = st.sidebar.selectbox("Learning Style", df["Learning_Style"].unique())
    focus_span = st.sidebar.selectbox("Focus Span", df["Focus_Span"].unique())
    preferred_time = st.sidebar.selectbox("Preferred Time", df["Preferred_Time"].unique())
    age = st.sidebar.number_input("Age", min_value=10, max_value=30, value=18)
    study_hours = st.sidebar.number_input("Study Hours per Day", min_value=0, max_value=24, value=2)
    motivation_level = st.sidebar.slider("Motivation Level (1-10)", 1, 10, 5)
    performance = st.sidebar.slider("Performance (1-100)", 0, 100, 70)
    data = {
        "Grade_Level": grade_level,
        "Learning_Style": learning_style,
        "Focus_Span": focus_span,
        "Preferred_Time": preferred_time,
        "Age": age,
        "Study_Hours": study_hours,
        "Motivation_Level": motivation_level,
        "Performance": performance
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()
input_transformed = preprocessor.transform(input_df)


prediction_encoded = model.predict(input_transformed)
prediction = label_encoder.inverse_transform(prediction_encoded)
st.subheader("✅ Recommended Study Method")
st.write(f"The recommended study method for this student is: **{prediction[0]}**")


cluster = kmeans.predict(input_transformed)[0]
st.subheader("📊 Cluster Assignment")
st.write(f"This student belongs to **Cluster {cluster}** (students with similar study profiles)")

st.subheader("📌 Cluster Insights")
df_processed = preprocessor.transform(df.drop("Recommended_Method", axis=1))
clusters_all = kmeans.predict(df_processed)
df["Cluster_Assignment"] = clusters_all

cluster_students = df[df["Cluster_Assignment"] == cluster]

st.write(f"There are **{cluster_students.shape[0]} students** in this cluster.")


method_counts = cluster_students["Recommended_Method"].value_counts(normalize=True)
st.write("**Study Methods Distribution in Cluster:**")
st.bar_chart(method_counts)

if st.checkbox("Show all students in this cluster"):
    st.dataframe(cluster_students.reset_index(drop=True))


if hasattr(model.named_steps["model"], "feature_importances_"):
    importances = model.named_steps["model"].feature_importances_
    feature_names = np.concatenate([
        preprocessor.named_transformers_["cat"].get_feature_names_out(),
        ["Age", "Study_Hours", "Motivation_Level", "Performance"]
    ])
    importance_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values(by="Importance", ascending=False)
    st.subheader("📈 Feature Importances (Random Forest)")
    st.bar_chart(importance_df.set_index("Feature"))


st.subheader("📝 Student Profile")
st.write(input_df)

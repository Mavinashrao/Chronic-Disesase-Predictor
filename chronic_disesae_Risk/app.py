import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Chronic Disease Predictor",
    page_icon="🩺",
    layout="wide"
)

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
h1, h2, h3 {
    color: #00d4ff;
    text-align: center;
}
.stButton>button {
    background-color: #00d4ff;
    color: black;
    font-size: 18px;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}
.stButton>button:hover {
    background-color: #0099cc;
    color: white;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

# ------------------ TITLE ------------------
st.markdown("<h1>🩺 Chronic Disease Risk Predictor</h1>", unsafe_allow_html=True)
st.markdown("<h3>AI-Based Patient Risk Stratification System</h3>", unsafe_allow_html=True)

# ------------------ LOAD MODEL ------------------
try:
    model = pickle.load(open('kmeans.pkl','rb'))
    scaler = pickle.load(open('scaler.pkl','rb'))
except:
    st.error("⚠️ Model files not found!")
    st.stop()

# ------------------ INPUT SECTION ------------------
st.markdown("## 🧾 Enter Patient Details")

col1, col2, col3 = st.columns(3)

with col1:
    preg = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose Level", 0, 200, 100)
    bp = st.number_input("Blood Pressure", 0, 150, 70)

with col2:
    skin = st.number_input("Skin Thickness", 0, 100, 20)
    insulin = st.number_input("Insulin Level", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 60.0, 25.0)

with col3:
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 1, 100, 30)

st.markdown("---")

# ------------------ PREDICTION BUTTON ------------------
if st.button("🔍 Predict Risk"):
    
    data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    # If scaler was fitted with feature names (DataFrame), preserve them to avoid warnings
    feature_names = getattr(scaler, 'feature_names_in_', None)
    if feature_names is not None:
        data_df = pd.DataFrame(data, columns=feature_names)
        data_scaled = scaler.transform(data_df)
    else:
        data_scaled = scaler.transform(data)
    cluster = model.predict(data_scaled)[0]

    st.markdown("## 📊 Prediction Result")

    if cluster == 1:
        st.success("🟢 LOW RISK")
        st.info("Patient shows healthy indicators. Maintain lifestyle.")
    elif cluster == 0:
        st.warning("🟡 MEDIUM RISK")
        st.info("Moderate risk. Regular monitoring recommended.")
    else:
        st.error("🔴 HIGH RISK")
        st.info("High probability of chronic condition. Consult doctor immediately.")

# ------------------ FOOTER ------------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:gray;'>Built with ❤️ using ML & Streamlit</p>",
    unsafe_allow_html=True
)
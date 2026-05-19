import streamlit as st
import pandas as pd
import pickle
import numpy as np
import time

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="STUDENT PERFORMANCE PREDICTOR", layout="centered")

# --- 2. ADVANCED CSS (Fixing Alignment & Sizing) ---
st.markdown("""
    <style>
    .stApp {
        background-color: #05070A;
    }
    
    /* Global Label Color */
    label, .stMarkdown p {
        color: #E0E0E0 !important;
    }
    
    /* MAIN CONTAINER BOX ALIGNMENT */
    [data-testid="stHorizontalBlock"] {
        align-items: stretch; /* Isse dono columns ki height barabar ho jayegi */
        gap: 2rem;
    }

    /* Styling the individual input cards to look uniform */
    div[data-testid="stVerticalBlock"] > div:has(div.stNumberInput),
    div[data-testid="stVerticalBlock"] > div:has(div.stSelectbox),
    div[data-testid="stVerticalBlock"] > div:has(div.stSlider) {
        background: #111418;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #1F2937;
        margin-bottom: 15px; /* Spacing between small boxes */
        min-height: 110px; /* Sabhi boxes ki minimum height fix kar di */
    }

    /* Title Styling */
    h1 {
        background: linear-gradient(to right, #00C9FF, #92FE9D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        font-weight: 800;
        font-size: 3rem !important;
    }

    /* Button Centering */
    .stButton {
        display: flex;
        justify-content: center;
    }

    /* Button Styling */
    .stButton>button {
        width: 100%;
        background: linear-gradient(45deg, #0078FF 0%, #00FBFF 100%);
        color: white !important;
        font-weight: bold !important;
        border: none !important;
        padding: 10px !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 15px rgba(0, 120, 255, 0.3);
    }
    /* Glowing Button */
    .stButton>button {
        width: 100%;
        background: linear-gradient(45deg, #00C9FF 0%, #92FE9D 100%);
        color: black !important;
        font-weight: bold !important;
        border: none !important;
        padding: 12px !important;
        border-radius: 10px !important;
        transition: 0.3s;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 0 20px rgba(0, 201, 255, 0.6);
    }
    </style>
    """, unsafe_allow_html=True)

# --- 3. MODEL LOAD ---
@st.cache_resource
def load_model():
    return pickle.load(open('student_model_simple.pkl', 'rb'))

model = load_model()

# --- 4. UI STRUCTURE ---
st.title("Student Performance Predictor")
st.markdown("<p style='text-align:center; color:#9CA3AF;'>Predicting Academic Success through Artificial Intelligence</p>", unsafe_allow_html=True)
st.write("<br>", unsafe_allow_html=True)

# Using columns for the main layout
col1, col2 = st.columns(2)

with col1:
    st.markdown("Academic Scores")
    g1 = st.number_input("First Period Grade (G1)", 0, 20, 10)
    g2 = st.number_input("Second Period Grade (G2)", 0, 20, 10)
    absences = st.number_input("Total Absences", 0, 100, 2)

with col2:
    st.markdown("Student Profile")
    age = st.slider("Student Age", 15, 22, 17)
    studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4], 
                             format_func=lambda x: ["<2 hrs", "2-5 hrs", "5-10 hrs", ">10 hrs"][x-1])
    failures = st.selectbox("Past Class Failures", [0, 1, 2, 3, 4])

# Center Button
st.write("<br>", unsafe_allow_html=True)
if st.button("PREDICT PERFORMANCE"):
    features = np.array([[g1, g2, absences, age, studytime, failures]])
    
    with st.spinner('Neural Engine Processing...'):
        time.sleep(0.8)
        prediction = model.predict(features)
        prob = model.predict_proba(features)[0]

    st.markdown("---")
    if prediction[0] == 1:
        st.balloons()
        st.success(f"Result: PASS")
        st.write(f"**Confidence:** {prob[1]*100:.1f}%")
        st.progress(prob[1])
        st.markdown("<center><p style='color:#4B5563; font-size:12px;'>G1 & G2 remain the highest weighted features for this prediction.</p></center>", unsafe_allow_html=True)
    else:
        st.error(f"Result: FAIL ")
        st.write(f"**Risk Level:** {prob[0]*100:.1f}%")
        st.progress(prob[0])
        st.markdown("<center><p style='color:#4B5563; font-size:12px;'>G1 & G2 remain the highest weighted features for this prediction.</p></center>", unsafe_allow_html=True)

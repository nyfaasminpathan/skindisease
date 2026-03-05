import streamlit as st

st.set_page_config(page_title="SkinCare AI", layout="wide")

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("""
    <h1 style='font-size:60px;'>AI-Powered Skin Disease Detection</h1>
    <p style='font-size:20px;'>
    Upload a skin image and let AI detect whether it's healthy or diseased.
    Fast, secure, and intelligent diagnosis support.
    </p>
    """, unsafe_allow_html=True)

    # Blue button styling
    st.markdown("""
    <style>
    div.stButton > button {
        background-color: #1f6fff;   /* Blue */
        color: white;
        font-size: 20px;
        padding: 14px 28px;
        border-radius: 12px;
        border: none;
        box-shadow: 0px 4px 12px rgba(31, 111, 255, 0.4);
    }
    div.stButton > button:hover {
        background-color: #155edb;   /* Darker blue */
        color: white;
        box-shadow: 0px 6px 16px rgba(31, 111, 255, 0.6);
        transform: scale(1.03);
        transition: 0.2s ease-in-out;
    }
    </style>
    """, unsafe_allow_html=True)

    # Highlighted blue button
    if st.button("🩺 Check Your Skin", use_container_width=True):
        st.switch_page("pages/predict.py")

with col2:
    st.image("assets/hero.png", use_container_width=True)

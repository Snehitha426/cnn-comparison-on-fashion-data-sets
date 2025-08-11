# app.py
import streamlit as st
import json
import os

st.set_page_config(page_title="Model Performance Dashboard", layout="centered")
st.title("📊 Model Performance Comparison")

results_path = 'results.json'

if os.path.exists(results_path):
    with open(results_path, 'r') as f:
        results = json.load(f)

    for model in results:
        st.markdown(f"## 🔍 {model['model']}")
        st.metric("✅ Accuracy", f"{model['accuracy']*100:.2f}%")
        st.metric("❌ Loss", f"{model['loss']:.4f}")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Precision", f"{model['precision']*100:.2f}%")
        col2.metric("Recall", f"{model['recall']*100:.2f}%")
        col3.metric("F1 Score", f"{model['f1_score']*100:.2f}%")

        st.write(f"**🕒 Training Time:** {model['training_time']}")
        st.write(f"**💾 Model Size:** {model['model_size']}")
        st.markdown("---")
else:
    st.error("results.json not found. Please run main.py to generate the results.")

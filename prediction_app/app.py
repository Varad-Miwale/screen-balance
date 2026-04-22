import streamlit as st
import pandas as pd
import pickle
import os

# --- 1. Load the Model ---
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'random_forest_model.pkl')
    if not os.path.exists(model_path):
        return None
    with open(model_path, 'rb') as file:
        return pickle.load(file)

model = load_model()

# --- 2. App UI Design ---
st.set_page_config(page_title="Screen Balance: Mental Health Risk Predictor", page_icon="📊", layout="centered")

st.title("📊 Social Media & Mental Health Predictor")
st.markdown("""
This application utilizes a **Random Forest Classifier** trained on the SMMH dataset. 
It predicts a user's relative **Risk Level of Depression** based on their reported social media habits.

Adjust the sliders and dropdowns in the sidebar to simulate a profile and see the model's prediction.
""")

if model is None:
    st.error("Model file not found! Please run `python train_model.py` in your terminal to generate the trained model.")
    st.stop()

# --- 3. User Input (Sidebar) ---
st.sidebar.header("User Profile & Habits")

age = st.sidebar.slider("Age", min_value=13, max_value=70, value=21, help="Age of the user")

time_spent = st.sidebar.selectbox("Average Time on Social Media (Hours)", 
                                  options=[0.5, 1.5, 2.5, 3.5, 4.5, 6.0], 
                                  format_func=lambda x: "Less than an Hour" if x == 0.5 
                                          else "More than 5 hours" if x == 6.0 
                                          else f"~{x} hours")

purposeless_use = st.sidebar.slider("Purposeless Use (1=Low, 5=High)", 1, 5, 3, help="How often they use social media without a specific purpose.")
distraction = st.sidebar.slider("Distraction Level (1=Low, 5=High)", 1, 5, 3, help="How often they get distracted by social media when busy.")
worry_level = st.sidebar.slider("Worry/Anxiety Level (1=Low, 5=High)", 1, 5, 3, help="How much they are bothered by worries.")
social_comp = st.sidebar.slider("Social Comparison (1=Low, 5=High)", 1, 5, 3, help="How often they compare themselves to others online.")
sleep_issues = st.sidebar.slider("Sleep Issues (1=Low, 5=High)", 1, 5, 3, help="How often they face issues regarding sleep.")


# --- 4. Run Prediction ---
st.divider()
st.subheader("Model Prediction")

if st.button("Predict Risk Level", type="primary"):
    
    # Structure input exactly as the model was trained
    input_data = pd.DataFrame({
        'Age': [age],
        'Time_Spent': [time_spent],
        'Purposeless_Use': [purposeless_use],
        'Distraction_Level': [distraction],
        'Worry_Level': [worry_level],
        'Social_Comparison': [social_comp],
        'Sleep_Issues': [sleep_issues]
    })
    
    prediction = model.predict(input_data)[0]
    
    # Extract prediction probability for confidence visualization
    prob = model.predict_proba(input_data)[0]
    confidence = max(prob) * 100
    
    # --- 5. Display Results ---
    if prediction == 0:
        st.success("### 🟢 LOW RISK")
        st.write("These social media habits suggest a lower likelihood of feeling depressed or down.")
    elif prediction == 1:
        st.warning("### 🟡 MEDIUM RISK")
        st.write("These habits show moderate signs of mental health strain and potential imbalance.")
    else:
        st.error("### 🔴 HIGH RISK")
        st.write("These patterns strongly correlate with feelings of depression. Significant screen-time balancing is recommended.")
        
    st.write(f"**Model Confidence:** {confidence:.1f}%")
    
st.markdown("---")
st.caption("Note: This is an academic prediction model for the Screen Balance project. It does not provide medical advice. Model accuracy is based on cross-sectional survey data.")
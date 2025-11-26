import streamlit as st
import pandas as pd
import joblib

# Load the saved model
@st.cache_resource  # Cache for performance
def load_model():
    return joblib.load('fraud_model.pkl')

model = load_model()
optimal_threshold = 0.3  # From your notebook; adjust if needed

# App title and description
st.title("🛡️ Real-time Fraud Detection")
st.markdown("Adjust the sliders and dropdowns to test different transaction scenarios:")

# Input widgets (mirroring your ipywidgets)
col1, col2 = st.columns(2)

with col1:
    amount = st.slider("💰 Amount:", min_value=1.0, max_value=5000.0, value=150.0, step=10.0)
    payment = st.selectbox("💳 Payment:", options=['credit card', 'debit card', 'PayPal', 'bank transfer', 'other'], index=0)
    category = st.selectbox("📦 Category:", options=['electronics', 'clothing', 'home & garden', 'books', 'other'], index=0)
    quantity = st.slider("📊 Quantity:", min_value=1, max_value=20, value=1, step=1)

with col2:
    age = st.slider("👤 Age:", min_value=18, max_value=100, value=35, step=1)
    device = st.selectbox("📱 Device:", options=['desktop', 'mobile', 'tablet', 'other'], index=0)
    account_age = st.slider("📅 Account Age (days):", min_value=0, max_value=3650, value=100, step=30)
    hour = st.slider("⏰ Hour:", min_value=0, max_value=23, value=12, step=1)

# Analyze button
if st.button("🔍 Analyze Transaction", type="primary"):
    # Create input DataFrame (column names must match your training data)
    input_data = pd.DataFrame({
        'Transaction Amount': [amount],
        'Payment Method': [payment],
        'Product Category': [category],
        'Quantity': [quantity],
        'Customer Age': [age],
        'Device Used': [device],
        'Account Age Days': [account_age],
        'Transaction Hour': [hour]
    })

    # Predict
    fraud_prob = model.predict_proba(input_data)[0, 1]

    # Determine risk level (adapted from your code)
    if fraud_prob >= 0.7:
        risk_level = "🚨 HIGH RISK"
        action = "AUTO-DECLINE"
        color = "red"
        explanation = "Multiple strong fraud indicators detected"
    elif fraud_prob >= optimal_threshold:
        risk_level = "⚠️ MEDIUM RISK"
        action = "MANUAL REVIEW"
        color = "orange"
        explanation = "Suspicious patterns detected - needs human review"
    elif fraud_prob >= 0.1:
        risk_level = "🔍 LOW RISK"
        action = "MONITOR"
        color = "blue"
        explanation = "Minor risk factors present"
    else:
        risk_level = "✅ VERY LOW RISK"
        action = "AUTO-APPROVE"
        color = "green"
        explanation = "Transaction appears legitimate"

    # Display results
    st.markdown(f"""
    <div style="border: 2px solid {color}; padding: 15px; border-radius: 10px; margin: 10px 0;">
        <h3 style="color: {color}; text-align: center;">{risk_level}</h3>
        <div style="text-align: center; font-size: 24px; font-weight: bold; color: {color};">
            Fraud Probability: {fraud_prob:.1%}
        </div>
        <p style="text-align: center;"><strong>Action:</strong> {action}</p>
        <p style="text-align: center;"><em>{explanation}</em></p>
    </div>
    """, unsafe_allow_html=True)

    # Risk factors analysis
    st.subheader("📊 Risk Factors Analysis:")
    risk_factors = []
    if amount > 1000:
        risk_factors.append("High transaction amount")
    if payment in ['bank transfer', 'other']:
        risk_factors.append("Higher-risk payment method")
    if category == 'electronics':
        risk_factors.append("High-value product category")
    if account_age < 30:
        risk_factors.append("New account")
    if hour in [0, 1, 2, 3, 4, 5]:
        risk_factors.append("Unusual transaction hour")

    if risk_factors:
        for factor in risk_factors:
            st.write(f"• {factor}")
    else:
        st.write("• No significant risk factors detected")

    # Progress bar
    st.progress(fraud_prob)
    st.caption(f"Fraud Probability: {fraud_prob:.1%}")

    # Model confidence
    confidence = "HIGH" if abs(fraud_prob - 0.5) > 0.3 else "MEDIUM" if abs(fraud_prob - 0.5) > 0.15 else "LOW"
    st.write(f"**Model Confidence:** {confidence}")

# Quick test scenarios (adapted as buttons)
st.subheader("Quick Test Scenarios:")
test_scenarios = [
    {'name': '🚨 High Risk', 'amount': 2500, 'payment': 'bank transfer', 'category': 'electronics', 'quantity': 5, 'age': 22, 'device': 'mobile', 'account_age': 5, 'hour': 3},
    {'name': '✅ Low Risk', 'amount': 75, 'payment': 'credit card', 'category': 'books', 'quantity': 1, 'age': 45, 'device': 'desktop', 'account_age': 500, 'hour': 14},
    {'name': '⚠️ Medium Risk', 'amount': 800, 'payment': 'PayPal', 'category': 'electronics', 'quantity': 2, 'age': 28, 'device': 'tablet', 'account_age': 60, 'hour': 22}
]

for scenario in test_scenarios:
    if st.button(scenario['name']):
        st.session_state.amount = scenario['amount']  # Use session_state to persist, but for simplicity, re-run app
        st.experimental_rerun()  # Re-run to update sliders (or use callbacks for better UX)

# Add a reset button
if st.button("🔄 Reset"):
    st.experimental_rerun()

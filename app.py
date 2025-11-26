import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def load_artifacts():
    model = joblib.load("xgb_pipeline.pkl")
    metadata = joblib.load("pipeline_metadata.pkl")
    return model, metadata

model, metadata = load_artifacts()

OPTIMAL_THRESHOLD = metadata['optimal_threshold']  

st.title("E-commerce Fraud Detection System")
st.markdown(f"""
**Model Performance**  
ROC-AUC: **{metadata['roc_auc']:.4f}** • Recall: **{metadata['recall']:.4f}** • Precision: **{metadata['precision']:.4f}** • F1: **{metadata['f1']:.4f}**  
**Decision Threshold:** {OPTIMAL_THRESHOLD} (optimized for high recall)
""")

col1, col2 = st.columns(2)

with col1:
    amount = st.slider("Transaction Amount ($)", 1.0, 5000.0, 120.0, step=5.0)
    payment_method = st.selectbox("Payment Method", 
        ["credit card", "debit card", "PayPal", "bank transfer", "other"])
    category = st.selectbox("Product Category", 
        ["electronics", "clothing", "home & garden", "books", "other"])
    quantity = st.slider("Quantity", 1, 20, 1)

with col2:
    age = st.slider("Customer Age", 18, 100, 35)
    device = st.selectbox("Device Used", ["desktop", "mobile", "tablet", "other"])
    account_age_days = st.slider("Account Age (days)", 0, 3650, 365, step=30)
    hour = st.slider("Transaction Hour", 0, 23, 14)

if st.button("Check for Fraud", type="primary"):
    input_df = pd.DataFrame([{
        "Transaction Amount": amount,
        "Payment Method": payment_method,
        "Product Category": category,
        "Quantity": quantity,
        "Customer Age": age,
        "Device Used": device,
        "Account Age Days": account_age_days,
        "Transaction Hour": hour
    }])

    fraud_prob = model.predict_proba(input_df)[0][1]
    prediction = 1 if fraud_prob >= OPTIMAL_THRESHOLD else 0

    prob_pct = fraud_prob * 100

    # Result
    if prediction == 1:
        st.error("FRAUDULENT TRANSACTION DETECTED")
        st.progress(fraud_prob)
        st.markdown(f"### Fraud Probability: **{prob_pct:.2f}%**")
        st.warning(f"Threshold = {OPTIMAL_THRESHOLD} → **Flagged**")
    else:
        st.success("Transaction appears legitimate")
        st.progress(fraud_prob)
        st.markdown(f"### Fraud Probability: **{prob_pct:.2f}%**")
        st.info(f"Below {OPTIMAL_THRESHOLD} → **Approved**")

    with st.expander("Details"):
        st.write("Raw fraud probability:", round(fraud_prob, 5))
        st.write("Threshold used:", OPTIMAL_THRESHOLD)
        st.write("Final decision:", "Fraud" if prediction else "Legitimate")
        st.dataframe(input_df.T.rename(columns={0: "Value"}))

st.markdown("### Try These Scenarios")
c1, c2, c3 = st.columns(3)
with c1:
    if st.button("High Risk (should flag)"):
        st.session_state.update(amount=4890, payment_method="bank transfer", category="electronics",
                                quantity=12, age=19, device="mobile", account_age_days=4, hour=3)
        st.experimental_rerun()
with c2:
    if st.button("Safe Transaction"):
        st.session_state.update(amount=74, payment_method="credit card", category="books",
                                quantity=1, age=51, device="desktop", account_age_days=2100, hour=15)
        st.experimental_rerun()
with c3:
    if st.button("Borderline Case"):
        st.session_state.update(amount=1100, payment_method="PayPal", category="electronics",
                                quantity=4, age=24, device="tablet", account_age_days=42, hour=2)
        st.experimental_rerun()

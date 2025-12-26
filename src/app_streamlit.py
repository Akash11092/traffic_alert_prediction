import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import os

# -------------------------
# Load CSV dynamically from same folder
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "network_traffic.csv")
data = pd.read_csv(csv_path)

# Convert Time to numeric Hour
data['Hour'] = pd.to_datetime(data['Time'], format='%H:%M').dt.hour

# Features & Target
X = data[['Hour']]
y = data['Traffic_Load']

# Train ML Model
model = LinearRegression()
model.fit(X, y)

# Automation Logic
def automated_action(predicted_load):
    if predicted_load < 70:
        return "Low - No Action"
    elif predicted_load < 100:
        return "Medium - Monitor"
    else:
        return "High - Scale Resources + Alert"

# Streamlit UI
st.title("Intelligent Network Traffic Prediction & Automation")

hour = st.slider("Select Hour to Predict Traffic", 0, 23)
pred = model.predict([[hour]])[0]
action = automated_action(pred)

st.write(f"Predicted Traffic Load at Hour {hour}: **{int(pred)}**")
st.write(f"Automated Action: **{action}**")

# Full day prediction table
future_hours = pd.DataFrame({'Hour': range(24)})
future_pred = model.predict(future_hours)
actions = [automated_action(load) for load in future_pred]
result = future_hours.copy()
result['Predicted_Traffic'] = future_pred.astype(int)
result['Automated_Action'] = actions

st.subheader("Predictions for Full Day")
st.table(result)

# Plot
st.subheader("Traffic Prediction Graph")
st.line_chart(result[['Predicted_Traffic']])

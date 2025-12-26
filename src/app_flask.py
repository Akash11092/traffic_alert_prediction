from flask import Flask, jsonify
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Load and prepare data
data = pd.read_csv("../dataset/network_traffic.csv")
data['Hour'] = pd.to_datetime(data['Time'], format='%H:%M').dt.hour
X = data[['Hour']]
y = data['Traffic_Load']

model = LinearRegression()
model.fit(X, y)

# Automation logic
def automated_action(predicted_load):
    if predicted_load < 70:
        return "Low - No Action"
    elif predicted_load < 100:
        return "Medium - Monitor"
    else:
        return "High - Scale Resources + Alert"

@app.route("/predict/<int:hour>")
def predict(hour):
    pred = model.predict([[hour]])[0]
    action = automated_action(pred)
    return jsonify({"Hour": hour, "Predicted_Traffic": int(pred), "Automated_Action": action})

if __name__ == "__main__":
    app.run(debug=True)

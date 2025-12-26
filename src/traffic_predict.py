import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "network_traffic.csv")
data = pd.read_csv(csv_path)

data['Hour'] = pd.to_datetime(data['Time'], format='%H:%M').dt.hour

X = data[['Hour']]
y = data['Traffic_Load']

model = LinearRegression()
model.fit(X, y)

future_hours = pd.DataFrame({'Hour': range(24)})
future_pred = model.predict(future_hours)

def automated_action(predicted_load):
    if predicted_load < 70:
        return "Low - No Action"
    elif predicted_load < 100:
        return "Medium - Monitor"
    else:
        return "High - Scale Resources + Alert"

actions = [automated_action(load) for load in future_pred]
result = future_hours.copy()
result['Predicted_Traffic'] = future_pred.astype(int)
result['Automated_Action'] = actions

print(result)

plt.figure(figsize=(10,5))
plt.plot(result['Hour'], result['Predicted_Traffic'], marker='o')
plt.title("Predicted Network Traffic")
plt.xlabel("Hour")
plt.ylabel("Traffic Load")
plt.grid(True)
plt.show()

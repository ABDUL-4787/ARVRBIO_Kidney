import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import numpy as np

# Load dataset
df = pd.read_csv(r'C:\Users\Lenovo\6thsem\Kidney\kidney-stone-dataset.csv')

features = ['ph', 'calc', 'osmo', 'urea']
X = df[features]
y = df['target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression(max_iter=1000)
model.fit(X_scaled, y)

print("--- JAVASCRIPT LOGIC ---")
print("const ML_MODEL = {")
print(f"  intercept: {model.intercept_[0]},")
print(f"  coef: {{ ph: {model.coef_[0][0]}, calc: {model.coef_[0][1]}, osmo: {model.coef_[0][2]}, urea: {model.coef_[0][3]} }},")
print(f"  mean: {{ ph: {scaler.mean_[0]}, calc: {scaler.mean_[1]}, osmo: {scaler.mean_[2]}, urea: {scaler.mean_[3]} }},")
print(f"  scale: {{ ph: {scaler.scale_[0]}, calc: {scaler.scale_[1]}, osmo: {scaler.scale_[2]}, urea: {scaler.scale_[3]} }}")
print("};")
print("""
function calculateRiskScore(ph, calc, osmo, urea) {
  // Standardize inputs
  const ph_scaled = (ph - ML_MODEL.mean.ph) / ML_MODEL.scale.ph;
  const calc_scaled = (calc - ML_MODEL.mean.calc) / ML_MODEL.scale.calc;
  const osmo_scaled = (osmo - ML_MODEL.mean.osmo) / ML_MODEL.scale.osmo;
  const urea_scaled = (urea - ML_MODEL.mean.urea) / ML_MODEL.scale.urea;

  const z = ML_MODEL.intercept + 
            (ML_MODEL.coef.ph * ph_scaled) + 
            (ML_MODEL.coef.calc * calc_scaled) + 
            (ML_MODEL.coef.osmo * osmo_scaled) + 
            (ML_MODEL.coef.urea * urea_scaled);
  const probability = 1 / (1 + Math.exp(-z));
  return probability * 100; // Return %
}
""")

from sklearn.metrics import accuracy_score, classification_report
y_pred = model.predict(X_scaled)
print("\n--- MODEL METRICS (Training Set) ---")
print(f"Accuracy: {accuracy_score(y, y_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y, y_pred))

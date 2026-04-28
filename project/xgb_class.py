import pandas as pd
import sys

try:
    import xgboost as xgb
except ImportError:
    print("XGBoost is not installed! Please run 'pip install xgboost' in your terminal.")
    sys.exit(1)

from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv(r'C:\Users\Lenovo\6thsem\Kidney\kidney-stone-dataset.csv')

# Features to use
features = ['ph', 'calc', 'osmo', 'urea']
X = df[features]
y = df['target']

# Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train XGBoost
model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
model.fit(X_train, y_train)

# Predictions and Metrics
y_pred = model.predict(X_test)
print("--- XGBOOST METRICS (Test Set) ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

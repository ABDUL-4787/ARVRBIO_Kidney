import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv(r'C:\Users\Lenovo\6thsem\Kidney\kidney-stone-dataset.csv')

# Features to use (matches the UI parameters we setup, but you can add others)
features = ['ph', 'calc', 'osmo', 'urea']
# features = ['gravity', 'ph', 'osmo', 'cond', 'urea', 'calc'] # Uncomment to use all features
X = df[features]
y = df['target']

# Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions and Metrics
y_pred = model.predict(X_test)
print("--- RANDOM FOREST METRICS (Test Set) ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Print feature importances so you know what the model prioritizes
importances = model.feature_importances_
print("\nFeature Importances:")
for f, imp in zip(features, importances):
    print(f"  {f}: {imp:.4f}")

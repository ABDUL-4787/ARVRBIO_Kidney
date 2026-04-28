import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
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

# Initialize and train Decision Tree
model = DecisionTreeClassifier(random_state=42, max_depth=5) # max_depth limited for interpretable output
model.fit(X_train, y_train)

# Predictions and Metrics
y_pred = model.predict(X_test)
print("--- DECISION TREE METRICS (Test Set) ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Print the tree structure to easily see the rule-based logic
print("\n--- EXTRACTED MODEL RULES (Tree Logic) ---")
tree_rules = export_text(model, feature_names=features)
print(tree_rules)

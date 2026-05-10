import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ---- LOAD DATASET ----
df = pd.read_csv("dataset.csv")

# Separate features and labels
X = df.drop("best_fit", axis=1)
y = df["best_fit"]

# Convert text labels to numbers
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# ---- TRAIN TEST SPLIT ----
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# ---- MODEL ----
model = RandomForestClassifier()
model.fit(X_train, y_train)

# ---- PREDICTION ----
y_pred = model.predict(X_test)

# ---- EVALUATION ----
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

# ---- USER INPUT PREDICTION ----

print("\n--- Test Your Own Profile ---")

creativity = int(input("Rate your creativity (1-10): "))
logic = int(input("Rate your logical thinking (1-10): "))
communication = int(input("Rate your communication (1-10): "))
patience = int(input("Rate your patience (1-10): "))
risk_taking = int(input("Rate your risk taking (1-10): "))

user_data = [[creativity, logic, communication, patience, risk_taking]]

pred = model.predict(user_data)[0]
confidence = max(model.predict_proba(user_data)[0])

print("\nYour Predicted Best Fit:", le.inverse_transform([pred])[0])
print("Confidence Score:", round(confidence, 2))

import matplotlib.pyplot as plt
import seaborn as sns

# ---- CORRELATION HEATMAP ----
plt.figure(figsize=(8, 6))
sns.heatmap(df.drop("best_fit", axis=1).corr(), annot=True, cmap="Blues")
plt.title("Feature Correlation Heatmap")
plt.show()

# ---- FEATURE IMPORTANCE ----
importances = model.feature_importances_
features = X.columns

plt.figure(figsize=(8, 6))
sns.barplot(x=importances, y=features)
plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()



import pickle

# Save trained model
pickle.dump(model, open("model.pkl", "wb"))

# Save label encoder
pickle.dump(le, open("label_encoder.pkl", "wb"))


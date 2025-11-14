# main.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import joblib

# 1️⃣ Load the dataset
data = pd.read_csv("train.csv")
print("✅ Data loaded successfully.")
print("Shape:", data.shape)
print("\nFirst 5 rows:\n", data.head())

# 2️⃣ Split features and target
X = data.drop(columns=['Cover_Type'])
y = data['Cover_Type']

# 3️⃣ Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4️⃣ Train the model
print("\n🚀 Training the Random Forest model...")
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# 5️⃣ Make predictions
y_pred = model.predict(X_test)

# 6️⃣ Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print("\n✅ Model Evaluation Complete!")
print(f"🎯 Accuracy: {accuracy * 100:.2f}%")
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# 7️⃣ Save the trained model
joblib.dump(model, 'forest_cover_model.pkl')
print("\n💾 Model saved as forest_cover_model.pkl")

# 8️⃣ Simple Visualization: Actual vs Predicted Distribution
plt.figure(figsize=(8, 4))
plt.hist([y_test, y_pred], label=['Actual', 'Predicted'],
         bins=np.arange(1, 9)-0.5, edgecolor='black')
plt.title("Actual vs Predicted Cover Type Distribution")
plt.xlabel("Cover Type (1–7)")
plt.ylabel("Count")
plt.legend()
plt.show()

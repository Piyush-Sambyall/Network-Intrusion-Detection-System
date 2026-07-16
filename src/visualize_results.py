"""

visualize_results.py
---------------------
Generates the confusion matrix heatmap and feature-importance bar chart
from the trained model + evaluation report.


"""
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

with open("../reports/evaluation_report.json") as f:
    results = json.load(f)

labels = results["class_labels"]
cm = np.array(results["confusion_matrix"])

# --- Confusion matrix heatmap ---
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
ax.set_xlabel("Predicted label")
ax.set_ylabel("Actual label")
ax.set_title(f"Confusion Matrix — Test Accuracy {results['test_accuracy_pct']}%")
plt.tight_layout()
plt.savefig("../reports/confusion_matrix.png", dpi=150)
plt.close()

# --- Feature importance ---
top_features = results["top_features"]
fig, ax = plt.subplots(figsize=(7, 5))
names = list(top_features.keys())
vals = list(top_features.values())
ax.barh(names[::-1], vals[::-1], color="#4C72B0")
ax.set_xlabel("Importance")
ax.set_title("Top 10 Feature Importances (Random_Forest)")
plt.tight_layout()
plt.savefig("../reports/feature_importance.png", dpi=150)
plt.close()

print("Saved confusion_matrix.png and feature_importance.png to ../reports/")

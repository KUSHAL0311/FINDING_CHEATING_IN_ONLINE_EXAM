import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
import joblib
import os
from datetime import datetime

# ---------------- Timestamp & Folder Setup ----------------
today_date = datetime.now().strftime("%Y-%m-%d")        # Folder per date
timestamp = datetime.now().strftime("%H-%M-%S")         # Time for file names

base_dir = "modelOutputs"
model_dir = os.path.join(base_dir, "models", today_date)
plot_dir = os.path.join(base_dir, "plots", today_date)

os.makedirs(model_dir, exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)

print(f"\n📁 Model folder: {model_dir}")
print(f"🖼️ Plot folder: {plot_dir}")

# ---------------- Load CSV ----------------
df = pd.read_csv(r"D:\python_latest\lookingOut_live_testScript\videolabeller\output_features\lastdata.csv")

# ---------------- Preprocess Target Column ----------------
df = df.rename(columns={"label": "cheating"})
df["cheating"] = df["cheating"].map({"Cheating": 1, "Not Cheating": 0})

print("\n✅ Renamed and converted target column:")
print(df["cheating"].value_counts())

# ---------------- Data Integrity Check ----------------
print("\n🔍 Data Integrity Check:")
print(df.info())
print("\nMissing Values per Column:\n", df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())

# ---------------- Features & Target ----------------
X = df[[
    "mid_x", "mid_y", "diff_x", "diff_y", "frame_width", "frame_height",
    "pitch", "yaw", "distance_cm", "face_width", "face_height"
]]
y = df["cheating"]

# ---------------- Balance Data with SMOTE ----------------
if y.value_counts().min() / y.value_counts().max() < 0.7:
    print("\n⚖️ Applying SMOTE for balancing...")
    smote = SMOTE(random_state=42)
    X, y = smote.fit_resample(X, y)
    print("Balanced Target Counts:\n", y.value_counts())
else:
    print("\n✅ No major imbalance, skipping SMOTE.")

# ---------------- Train/Test Split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ---------------- Train Decision Tree ----------------
clf = DecisionTreeClassifier(max_depth=5, random_state=42, class_weight="balanced")
clf.fit(X_train, y_train)

# ---------------- Evaluation ----------------
y_pred = clf.predict(X_test)
report = classification_report(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

print("\n📈 Classification Report:\n", report)
print("\n📉 Confusion Matrix:\n", conf_matrix)
print(f"\n🎯 Accuracy: {accuracy:.4f}")

# ---------------- Save Metrics to Text File ----------------
metrics_path = os.path.join(model_dir, f"model_metrics_{today_date}_{timestamp}.txt")
with open(metrics_path, "w") as f:
    f.write("Decision Tree Model Performance\n")
    f.write(f"Date: {today_date}\nTime: {timestamp}\n\n")
    f.write(f"Accuracy: {accuracy:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(report + "\n")
    f.write("Confusion Matrix:\n")
    f.write(str(conf_matrix) + "\n")
print(f"\n🧾 Metrics saved to: {metrics_path}")

# ---------------- Feature Importance ----------------
importances = clf.feature_importances_
feature_importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\n📊 Feature Importance Scores:")
print(feature_importance_df)

# ---------------- Save Feature Importance Plot ----------------
plt.figure(figsize=(8, 6))
plt.barh(feature_importance_df["Feature"], feature_importance_df["Importance"])
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("Feature Importance - Decision Tree")
plt.gca().invert_yaxis()

feature_plot_path = os.path.join(plot_dir, f"feature_importance_{today_date}_{timestamp}.png")
plt.savefig(feature_plot_path, bbox_inches="tight", dpi=300)
plt.close()
print(f"📊 Feature importance image saved to: {feature_plot_path}")

# ---------------- Visualize & Save Decision Tree ----------------
plt.figure(figsize=(20, 10))
plot_tree(
    clf,
    feature_names=X.columns,
    class_names=["Not Cheating", "Cheating"],
    filled=True,
    max_depth=5  # ✅ Limit visualization to 5 levels
)
plt.title("Decision Tree (max depth=5)")

tree_plot_path = os.path.join(plot_dir, f"decision_tree_{today_date}_{timestamp}.png")
plt.savefig(tree_plot_path, bbox_inches="tight", dpi=300)
plt.close()
print(f"🌳 Decision tree image saved to: {tree_plot_path}")

# ---------------- Save Model ----------------
model_path = os.path.join(model_dir, f"decision_tree_model_{today_date}_{timestamp}.pkl")
joblib.dump(clf, model_path)
print(f"\n💾 Model saved as: {model_path}")

print("\n✅ All outputs saved successfully!")

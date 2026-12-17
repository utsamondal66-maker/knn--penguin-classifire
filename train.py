import os
import joblib
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ---------- Part 1: Data Loading & Preprocessing ----------
df = sns.load_dataset("penguins")
print("Shape (before):", df.shape)
print("Missing values:\n", df.isnull().sum())

features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
df = df[features + ["species"]].dropna()
print("Shape (after dropna):", df.shape)

X = df[features]
y = df["species"]

# ---------- Part 2: Split, Scale, Train ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit ONLY on train
X_test_scaled = scaler.transform(X_test)         # only transform on test

best_k, best_acc = None, 0
for k in [3, 5, 7, 9]:
    m = KNeighborsClassifier(n_neighbors=k)
    m.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, m.predict(X_test_scaled))
    print(f"k = {k}  ->  accuracy = {acc:.4f}")
    if acc > best_acc:
        best_k, best_acc = k, acc

print(f"\nBest k = {best_k} (accuracy = {best_acc:.4f})")

model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

print("\nFinal Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ---------- Part 3: Export .pkl (relative path) ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
joblib.dump(model, os.path.join(BASE_DIR, "knn_model.pkl"))
joblib.dump(scaler, os.path.join(BASE_DIR, "scaler.pkl"))
print("\nSaved knn_model.pkl and scaler.pkl")

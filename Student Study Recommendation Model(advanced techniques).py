import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from sklearn.cluster import KMeans

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("student_study_data.csv")

# Features and target
X = df.drop("Recommended_Method", axis=1)
y = df["Recommended_Method"]

# Encode target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Categorical and numerical columns
categorical_cols = ["Grade_Level", "Learning_Style", "Focus_Span", "Preferred_Time"]
numerical_cols = ["Age", "Study_Hours", "Motivation_Level", "Performance"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ("num", StandardScaler(), numerical_cols)
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# -----------------------------
# Preprocess and balance
# -----------------------------
X_train_trans = preprocessor.fit_transform(X_train)
X_test_trans = preprocessor.transform(X_test)

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_trans, y_train)

# -----------------------------
# Define base models
# -----------------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
nn_model = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=500, random_state=42)
lr_model = LogisticRegression(max_iter=500, class_weight="balanced")

# -----------------------------
# Voting Classifier Ensemble
# -----------------------------
ensemble_model = VotingClassifier(
    estimators=[('rf', rf_model), ('nn', nn_model), ('lr', lr_model)],
    voting='soft'
)

# Train ensemble
ensemble_model.fit(X_train_bal, y_train_bal)

# -----------------------------
# Evaluate ensemble
# -----------------------------
y_pred = ensemble_model.predict(X_test_trans)
print("### Ensemble Model Performance ###")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.title("Ensemble Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -----------------------------
# KMeans Clustering
# -----------------------------
X_processed = preprocessor.transform(X)
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_processed)
df["Cluster_Assignment"] = clusters

# Cluster distribution
for c in range(5):
    print(f"\nCluster {c} Study Method Distribution:")
    print(df[df["Cluster_Assignment"]==c]["Recommended_Method"].value_counts(normalize=True))

# Optional PCA visualization
from sklearn.decomposition import PCA
X_pca = PCA(n_components=2).fit_transform(X_processed)
plt.figure(figsize=(7,6))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=clusters, palette="tab10", s=50, alpha=0.7)
plt.title("KMeans Clusters (PCA Reduced to 2D)")
plt.show()

# -----------------------------
# Save models and preprocessors
# -----------------------------
joblib.dump(ensemble_model, "ensemble_student_model.pkl")
joblib.dump(preprocessor, "student_preprocessor.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
joblib.dump(smote, "student_smote.pkl")
joblib.dump(kmeans, "kmeans_student_model.pkl")

print("✅ All models, preprocessors, and cluster model saved!")

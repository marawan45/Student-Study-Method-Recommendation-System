import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE

df = pd.read_csv("student_study_data.csv")

X = df.drop("Recommended_Method", axis=1)
y = df["Recommended_Method"]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

categorical_cols = ["Grade_Level", "Learning_Style", "Focus_Span", "Preferred_Time"]
numerical_cols = ["Age", "Study_Hours", "Motivation_Level", "Performance"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ("num", StandardScaler(), numerical_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

X_train_transformed = preprocessor.fit_transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_transformed, y_train)

models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=500, class_weight="balanced"),
    "NeuralNetwork": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
}

for name, model in models.items():
    clf = Pipeline(steps=[("model", model)])
    clf.fit(X_train_bal, y_train_bal)
    y_pred = clf.predict(X_test_transformed)

    print(f"\n=== {name} ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # ...existing code...
    joblib.dump(clf, f"{name}_student_model.pkl")

models_params = {
    "RandomForest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5],
            "model__min_samples_leaf": [1, 2],
            "model__max_features": ["auto", "sqrt"]
        }
    },
    "LogisticRegression": {
        "model": LogisticRegression(max_iter=500, class_weight="balanced"),
        "params": {
            "model__C": [0.01, 0.1, 1, 10],
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs"]
        }
    },
    "NeuralNetwork": {
        "model": MLPClassifier(max_iter=500, random_state=42),
        "params": {
            "model__hidden_layer_sizes": [(64,32), (128,64)],
            "model__activation": ["relu", "tanh"],
            "model__alpha": [0.0001, 0.001],
            "model__learning_rate": ["constant", "adaptive"]
        }
    }
}

best_models = {}

for name, mp in models_params.items():
    pipeline = Pipeline([("model", mp["model"])])
    grid = GridSearchCV(pipeline, mp["params"], cv=3, n_jobs=-1, scoring="accuracy")
    grid.fit(X_train_bal, y_train_bal)
    best_model = grid.best_estimator_
    best_models[name] = best_model
    
    y_pred = best_model.predict(X_test_transformed)
    print(f"\n=== {name} ===")
    print("Best Parameters:", grid.best_params_)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title(f"{name} Confusion Matrix")
    plt.show()
    
    joblib.dump(best_model, f"{name}_best_model.pkl")

onehot_cols = preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_cols)
all_features = np.concatenate([onehot_cols, numerical_cols])

if "RandomForest" in best_models:
    importances = best_models["RandomForest"].named_steps["model"].feature_importances_
    feature_importance_df = pd.DataFrame({"Feature": all_features, "Importance": importances}).sort_values(by="Importance", ascending=False)
    plt.figure(figsize=(10,6))
    sns.barplot(x="Importance", y="Feature", data=feature_importance_df)
    plt.title("Feature Importance - RandomForest")
    plt.show()

joblib.dump(preprocessor, "student_preprocessor.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
joblib.dump(smote, "student_smote.pkl")

X_processed = preprocessor.transform(X)
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_processed)
df["Cluster"] = clusters
print(df.groupby("Cluster")["Recommended_Method"].value_counts(normalize=True))

X_pca = PCA(n_components=2).fit_transform(X_processed)

plt.figure(figsize=(7,6))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=clusters, palette="tab10", s=50, alpha=0.7)
plt.title("KMeans Clusters (PCA Reduced to 2D)")
plt.show()

plt.figure(figsize=(7,6))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=y, palette="Set2", s=50, alpha=0.7)
plt.title("True Study Methods (PCA Reduced to 2D)")
plt.show()

joblib.dump(kmeans, "KMeans_student_model.pkl")
print("All models and preprocessors saved!")

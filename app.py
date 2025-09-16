import gradio as gr
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE

def train_best_model():
    df = pd.read_csv("Cancer_Data_Top.csv")
    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    X_imputed = SimpleImputer(strategy="mean").fit_transform(X)
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_imputed, y_encoded)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_res)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_res, test_size=0.2, random_state=42)
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "KNN": KNeighborsClassifier(),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42)
    }
    scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        scores[name] = roc_auc_score(y_test, y_prob)
    best_name = max(scores, key=scores.get)
    if best_name == "Random Forest":
        grid = {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2]
        }
        estimator = RandomForestClassifier(random_state=42)
    elif best_name == "Decision Tree":
        grid = {
            "criterion": ["gini", "entropy"],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2]
        }
        estimator = DecisionTreeClassifier(random_state=42)
    elif best_name == "KNN":
        grid = {
            "n_neighbors": [3, 5, 7],
            "weights": ["uniform", "distance"]
        }
        estimator = KNeighborsClassifier()
    else:
        grid = {
            "n_estimators": [100, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.05, 0.1]
        }
        estimator = XGBClassifier(eval_metric="logloss", random_state=42)
    clf = GridSearchCV(estimator, grid, cv=5, scoring="roc_auc", n_jobs=-1)
    clf.fit(X_train, y_train)
    return clf.best_estimator_, scaler, le, X.columns.tolist()

best_model, scaler, label_encoder, feature_names = train_best_model()

def predict_diagnosis(*inputs):
    X_user = np.array(inputs, dtype=float).reshape(1, -1)
    X_user_scaled = scaler.transform(X_user)
    pred = best_model.predict(X_user_scaled)[0]
    label = label_encoder.inverse_transform([pred])[0]
    return f"Predicted Diagnosis: {label}"

with gr.Blocks(title="Cancer Diagnosis Predictor") as demo:
    gr.Markdown("## 🩺 Breast Cancer Diagnosis Prediction")
    gr.Markdown("Enter the following features to predict the diagnosis:")
    inputs = []
    with gr.Row():
        for i, col in enumerate(feature_names):
            if i % 4 == 0 and i != 0:
                with gr.Row():
                    pass
            inputs.append(gr.Number(label=col))
    output = gr.Textbox(label="Prediction", lines=2)
    gr.Button("Predict").click(predict_diagnosis, inputs=inputs, outputs=output)

if __name__ == "__main__":
    demo.launch()


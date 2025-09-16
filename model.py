import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException


df = pd.read_csv("Cancer_Data_Top.csv")
X, y = df.drop("diagnosis", axis=1), df["diagnosis"]

y = LabelEncoder().fit_transform(y)
X = SimpleImputer(strategy="mean").fit_transform(X)
X, y = SMOTE(random_state=42).fit_resample(X, y)
X = StandardScaler().fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


models = {
    "RandomForest": (RandomForestClassifier(random_state=42), {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "bootstrap": [True, False]
    }),
    "DecisionTree": (DecisionTreeClassifier(random_state=42), {
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 5]
    }),
    "LogisticRegression": (LogisticRegression(max_iter=1000, random_state=42), {
        "C": [0.1, 1, 10],
        "penalty": ["l2"],
        "solver": ["lbfgs"]
    })
}

mlflow.set_tracking_uri("http://localhost:5000")
model_registry_name = "CancerClassifier"

best_model, best_model_name, best_score, best_params = None, None, 0, None


for name, (model, params) in models.items():
    grid = GridSearchCV(model, params, cv=5, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)


    y_prob = grid.predict_proba(X_test)[:, 1] if hasattr(grid.best_estimator_, "predict_proba") else grid.decision_function(X_test)
    score = roc_auc_score(y_test, y_prob)

    if score > best_score:
        best_model, best_model_name, best_score, best_params = grid.best_estimator_, name, score, grid.best_params_


y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else best_model.decision_function(X_test)

metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1": f1_score(y_test, y_pred),
    "ROC-AUC": roc_auc_score(y_test, y_prob)
}


try:
    with mlflow.start_run(run_name=f"{best_model_name}_Run") as run:
      
        mlflow.log_param("Model", best_model_name)
        mlflow.log_params(best_params)
        mlflow.log_metrics(metrics)

        try:
            mlflow.sklearn.log_model(best_model, artifact_path="model", registered_model_name=model_registry_name)
            print(f"Model registered as '{model_registry_name}' in MLflow.")
        except MlflowException as e:
            print("MLflow registration skipped:", e)

        print("MLflow Run ID:", run.info.run_id)
        print("MLflow Run Name:", run.data.tags.get("mlflow.runName"))

except Exception as e:
    print("MLflow run failed. Logging skipped:", e)


print(f"\nBest Model: {best_model_name}")
print(f"Best Parameters: {best_params}")
print(f"Best ROC-AUC Score: {best_score:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))










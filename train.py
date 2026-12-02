import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("tumor-classifier")

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

candidates = {
    "logreg": Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ]),
    "xgboost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1),
}

for name, model in candidates.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = {
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
        }
        mlflow.log_param("model_type", name)
        mlflow.log_metrics(metrics)
        flavor = mlflow.xgboost if name == "xgboost" else mlflow.sklearn
        flavor.log_model(
            model,
            name="model",
            input_example=X_test.head(2),
            registered_model_name="tumor-classifier",
        )
        print(name, {k: round(v, 3) for k, v in metrics.items()})

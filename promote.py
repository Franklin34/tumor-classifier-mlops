from mlflow import MlflowClient
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

# Elige la versión con mejor F1 y márcala como "champion"
best = max(
    client.search_model_versions("name='tumor-classifier'"),
    key=lambda v: client.get_run(v.run_id).data.metrics["f1"],
)
client.set_registered_model_alias("tumor-classifier", "champion", best.version)
print(f"champion = version {best.version}")
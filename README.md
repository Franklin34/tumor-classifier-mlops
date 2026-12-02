# tumor-classifier-mlops

Tumor Classifier: end-to-end ML lifecycle with MLflow. Trains and compares a logistic regression baseline and XGBoost to classify breast tumors as benign or malignant, tracks experiments and versions models in MLflow, promotes the best model with a registry alias, and serves it with FastAPI in Docker.

## Pipeline

```bash
python train.py     # trains logreg and XGBoost, logs both to MLflow
python promote.py   # sets the "champion" alias on the version with the best F1
python -m uvicorn serve:app   # serves models:/tumor-classifier@champion
```

## Docker

```bash
docker build -t tumor-classifier .
docker run --rm -p 8000:8000 tumor-classifier

curl localhost:8000/healthz
```

`POST /predict` takes a list of rows with the dataset's 30 features (see `input_example.json` inside `mlruns/`). Interactive docs are at `http://localhost:8000/docs`.

The [Dockerfile](Dockerfile) is multi-stage:

1. **builder**: creates a venv with the dependencies from [requirements-serve.txt](requirements-serve.txt) (pinned to the training versions so the model deserializes correctly) and prepares the artifacts.
2. **runtime**: `python:3.14-slim` with only the venv, `serve.py` and the artifacts. Runs as an unprivileged user (`app`, UID 10001), with a `HEALTHCHECK` on `/healthz`.

### How the model gets into the image (just to get started)

For now the image **includes `mlflow.db` and `mlruns/`** copied from the repo, so the `champion` model is baked into the image. MLflow stores absolute host paths in the database, so the build rewrites them to `/app/mlruns/...`.

Limitations of this approach:

- Changing the champion (`promote.py`) requires rebuilding and redeploying the image.
- The database and artifacts end up in the image layers.
- The image is ~1.9 GB because full `mlflow` pulls in many dependencies; `serve.py` only needs to load the model.

### In production

The model would not ship inside the image. The image would only contain the `serve.py` code, and the model would be fetched at startup from a central registry:

- **MLflow server** (database backend, artifacts in S3/GCS): `serve.py` would call `mlflow.set_tracking_uri("https://mlflow.my-company.com")` (via the `MLFLOW_TRACKING_URI` environment variable) and keep loading `models:/tumor-classifier@champion`. Promoting a new champion would not require rebuilding the image.
- **Vertex AI Model Registry**: the model would be registered there (for example from the training pipeline) and served through a Vertex AI endpoint, or the container would download the artifacts of the version with the desired alias from GCS at startup.

In both cases the image is smaller, code and model deployments are decoupled, and credentials are injected through the environment (service account / workload identity) rather than baked into the image.

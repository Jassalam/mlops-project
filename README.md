# MLOps Project

Use this repository as a **template** for your MLOps project. You will turn a notebook-based taxi trip-duration model into a reproducible MLOps workflow. You version training data with DVC, track runs with MLflow, automate training with GitHub Actions, serve predictions through an API, and monitor the system with Evidently, Prometheus, and Grafana.

The training notebook is included so you can start from the model used in the monitoring lesson. Keep your project small and use pull requests in your own repository to track your work, even when working alone.

## Learning Objectives

By the end of this repository, you should be able to:

- Convert notebook experimentation into reusable training code.
- Automate retraining with GitHub Actions.
- Version training data and model artifacts with DVC and MLflow.
- Serve a trained model through an API.
- Monitor model behavior, data quality and operational metrics with an observability stack.

## Learning Path

| File / Folder | Description |
|---|---|
| [**Project Description**](project-description.md) | Assignment brief, deliverables, and suggested milestones. |
| [**01 - Train an ML Model**](01-train-ml-model.ipynb) | Supplied taxi training notebook to refactor into reusable Python code. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**assets**](assets/) | Visual aids referenced in the repository. |
| [**solution/README.md**](solution/README.md) | Optional reference workflow using Iris, DVC, MLflow, FastAPI, and monitoring. |
| [**solution/src**](solution/src/) | Data preparation, training, API, and report scripts for the reference solution. |
| [**solution/monitoring**](solution/monitoring/) | Prometheus configuration and provisioned Grafana dashboard. |
| [**solution/docker-compose.yaml**](solution/docker-compose.yaml) | The three-service reference stack. |
| [**.github/workflows/reference-solution.yaml**](.github/workflows/reference-solution.yaml) | Existing workflow that validates the reference pipeline and API. |
| [**pyproject.toml**](pyproject.toml) | Project configuration and dependencies. |
| [**uv.lock**](uv.lock) | Dependency lock file shared by the notebook and reference solution. |

The starter notebook comes from [mle-monitoring-in-ml](https://github.com/neuefische/mle-monitoring-in-ml/blob/2a805a98f7d6cf2266b291c0984c98f93bc6d9d3/01-train-ml-model.ipynb). The Iris solution illustrates the operational workflow; it is not a replacement for refactoring your taxi model.

## Project Flow

```mermaid
flowchart TD
    A["Training data"] --> B["DVC versioning"]
    B --> C["GitHub Actions training job"]
    C --> D["MLflow run tracking"]
    C --> E["Trained model artifact"]
    E --> F["Prediction API"]
    F --> G["Prometheus metrics"]
    F --> H["Evidently monitoring"]
    G --> I["Grafana dashboards"]
    H --> J["HTML drift report"]
```

## Local Data Services

The notebook uses a local MLflow SQLite tracking store. The reference solution provides an API, Prometheus, and Grafana through Docker Compose:

| Service | Local URL |
|---|---|
| Notebook MLflow UI (when started) | <http://127.0.0.1:5000> |
| Reference prediction API / Swagger UI | <http://127.0.0.1:8000/docs> |
| Prometheus targets | <http://127.0.0.1:9090/targets> |
| Grafana | <http://127.0.0.1:3000> |

Grafana's initial local login is `admin` / `admin`. These services and default credentials are for local learning, not public deployment. Follow [solution/README.md](solution/README.md) to start the reference stack.

## Prerequisites

- **Docker Desktop**: required for the reference monitoring stack and for validating a containerized project. Follow the [installation instructions](https://docs.docker.com/get-docker/) if you do not have it yet. Make sure it is **installed and running** before starting the containers.

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

Rebuild existing Docker images with `--pull --no-cache` after this update
to refresh their system certificates and dependencies.

> [!NOTE]
> Throughout these steps, text in angle brackets like `<repo-name>` is a **placeholder**. Replace it, including the `< >` brackets, with your own value. For example, `cd <repo-name>` becomes `cd mle-mlops-project`.

### 1. Use This Repository as a Template

Click **Use this template** on GitHub.

When creating the repository:

- Set yourself as the **Owner**
- Choose a repository name
- Disable **Include all branches**
- Click **Create repository**

> [!IMPORTANT]
> If you are working in pairs or groups, only **one person** should complete this step.

---

### 2. Add Collaborators (Pairs/Groups Only)

If working with teammates:

1. Open the repository on GitHub
2. Go to **Settings → Collaborators**
3. Add your teammates as collaborators
4. Share the repository link with your team

Teammates should accept the invitation before continuing.

---

### 3. Clone the Repository

Copy the SSH URL from the **Code** button on GitHub, then run:

```bash
git clone <copied-ssh-url>
```

The copied SSH URL will look like `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. Move into the Project Folder and Install Dependencies

This project uses Python 3.13. The command below installs all dependencies and creates a virtual environment in `.venv/`.

```bash
cd <repo-name>
uv sync
```

The notebook and `solution/` share this environment. Do not create another environment inside `solution/`.

---

### 5. Create the Environment File

Copy the template once:

```bash
cp .env.example .env
```

Keep the default local tracking URI for the taxi notebook. The Iris reference solution manages its own tracking store in `solution/mlflow.db`.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only `.env.example`, with placeholder or default values, belongs in the repository.

---

### 6. Open the Repository in VS Code

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

Then open [01-train-ml-model.ipynb](01-train-ml-model.ipynb) and select the Python environment created by `uv sync` as the kernel.

Run the notebook from the project root. Python commands use `uv run`, so the environment is selected automatically; no manual activation is needed.

## Taxi Training Pipeline

The taxi model from the notebook is refactored into [`src/`](src/) and wired into a DVC pipeline at the repository root:

| Stage | Command | Output |
|---|---|---|
| `download` | `python -m src.download_data` | `data/raw/<color>_tripdata_<year>-<month>.parquet` (from the public TLC bucket) |
| `train` | `python -m src.train` | `models/model.joblib`, `models/model_metadata.json`, `reports/train_metrics.json` |

Which month to train on and the split settings live in [`params.yaml`](params.yaml). Reproduce the pipeline with:

```bash
uv run dvc repro          # re-runs only stages whose code, data or params changed
uv run dvc metrics show   # RMSE and row counts
```

`dvc.lock` pins the md5 of the downloaded data, the code and the parameters, so a change in the upstream file is visible as a changed lock. Each training run is logged to the `green-taxi-monitoring` MLflow experiment with its params, RMSE, model, the data file (with its md5 as the dataset digest) and the git commit, and is registered as `green-taxi-ride-duration@production`. Inspect runs with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### Automated Retraining (GitHub Actions)

[`.github/workflows/train-taxi.yaml`](.github/workflows/train-taxi.yaml) runs on pushes to `main` and pull requests that touch `src/`, `params.yaml`, `dvc.yaml`, `dvc.lock` or dependencies, and manually via **Run workflow**. It installs the locked environment (`uv sync --locked`), runs `uv run dvc repro`, checks that the downloaded data matches the md5 pinned in `dvc.lock`, writes the metrics diff to the job summary, and uploads the model, metrics and MLflow store (`mlflow.db`, `mlruns/`) as a workflow artifact. Set a `MLFLOW_TRACKING_URI` repository secret to log to a remote MLflow server instead.

### Prediction API

[`src/api.py`](src/api.py) serves the model trained by `dvc repro` (`models/model.joblib`), loading it once at startup and applying the same feature preparation as training.

```bash
uv run uvicorn src.api:app --reload        # Swagger UI at http://127.0.0.1:8000/docs
# or in Docker, mounting the trained model:
docker build -t taxi-api . && docker run --rm -p 8000:8000 -v "$PWD/models:/app/models:ro" taxi-api
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 1.5}'
# {"duration_minutes": 9.81, "model_version": "3", "mlflow_run_id": "..."}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `GET /model` | Served model metadata: dataset, data md5, RMSE, MLflow run and registry version |
| `POST /predict` | Predict duration in minutes. Zone IDs must be 1-265 and `trip_distance` 0.1-100 miles (the training range); invalid input returns HTTP 422 |

Because `trip_distance` is the measured taximeter distance, the API predicts durations for completed trips (historical replay), not ETAs at pickup. `uv run python -m src.check_api` smoke-tests the API in-process and runs in CI after training.

### Monitoring (Prometheus, Grafana, Evidently)

```mermaid
flowchart LR
    A["send_requests.py<br/>(2024-02 replay or --shift)"] --> B["FastAPI /predict"]
    B --> C["/metrics"] --> D["Prometheus"] --> E["Grafana dashboard"]
    B --> F["monitoring/requests.csv"] --> G["generate_report.py<br/>(Evidently)"]
    H["Training month 2024-01<br/>+ model predictions"] --> G
    G --> I["monitoring/reports/*.html + *.json"]
```

Run the stack (after `uv run dvc repro`):

```bash
docker compose up --build -d                       # API :8000, Prometheus :9090, Grafana :3000 (admin/admin)
uv run python -m src.send_requests --n 1000        # replay real 2024-02 trips
uv run python -m src.send_requests --n 1000 --shift  # deliberately shifted batch
uv run python -m src.generate_report --last 1000   # Evidently report on the latest batch
docker compose down
```

**Prometheus metrics** (`GET /metrics`):

| Metric | Type | What it tracks |
|---|---|---|
| `taxi_api_http_requests_total{method,path,status}` | counter | Traffic, 422 validation rejects, 5xx errors |
| `taxi_api_http_request_duration_seconds{path}` | histogram | Latency (p50/p95) |
| `taxi_api_predicted_duration_minutes` | histogram | Distribution of model outputs |
| `taxi_api_input_trip_distance_miles` | histogram | Distribution of the main numeric input |
| `taxi_api_model_info{model_version,mlflow_run_id,dataset}` / `taxi_api_model_rmse_minutes` | gauge | Which model is served and its offline RMSE |

**Grafana**: the provisioned *Green Taxi Trip Duration API* dashboard has a *Service health* row (predictions served, request rate, 5xx error rate, 422 rejects, requests by status, p50/p95 latency) and a *Model behaviour* row (served model version, offline RMSE, mean predicted duration, mean input distance, prediction percentiles and distribution).

**Evidently**: every successful prediction is appended to `monitoring/requests.csv`. `src/generate_report.py` compares those rows (inputs + served prediction) with a 5,000-trip sample of the training month scored by the same model, using `DataDriftPreset` and `DataSummaryPreset`, and writes an HTML report plus a JSON drift summary to `monitoring/reports/`.

Results for 500-request batches (drift score; ✓ = drift detected):

| Batch | `trip_distance` (Wasserstein) | `prediction` (Wasserstein) | `PULocationID` (Jensen-Shannon) | `DOLocationID` (Jensen-Shannon) | Drifted columns |
|---|---|---|---|---|---|
| Control: held-out 2024-01 trips | 0.06 | 0.08 | 0.18 | 0.24 | 0 % |
| Replay: real 2024-02 trips | 0.06 | 0.06 | 0.17 | 0.25 | 0 % |
| Shifted: 2.5x distance, 5 pickup zones | **1.66 ✓** | **1.58 ✓** | **0.49 ✓** | 0.25 | 75 % |

Interpretation:

- February traffic looks like January: no drift in inputs or predictions, so the January model is still appropriate for it.
- The shifted batch is flagged on exactly the columns that were changed, plus the prediction, which follows `trip_distance` (mean predicted duration jumps from ~13.8 to ~24 min, also visible on the Grafana dashboard). `DOLocationID`, which was not changed, is correctly not flagged.
- With ~250 zone categories, a few hundred requests from an *unchanged* distribution already reach Jensen-Shannon distances of ~0.2 (see the control batch), so the default 0.1 threshold would flag drift on every batch. The categorical threshold is set to 0.3, above this sampling-noise floor.
- Inputs are logged from a historical replay: `trip_distance` is the measured taximeter distance, so these checks monitor completed trips, not pickup-time requests.

## References & Further Reading

- [DVC Pipelines](https://dvc.org/doc/user-guide/pipelines): Version training inputs and reproduce dependent stages.
- [MLflow Model Registry Workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow/): Register models, manage versions, and assign aliases.
- [Evidently Reports](https://docs.evidentlyai.com/docs/library/report): Compare reference and current datasets and export reports.
- [Prometheus Overview](https://prometheus.io/docs/introduction/overview/): Understand metric scraping, time series, and PromQL queries.
- [Grafana Provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/): Load data sources and dashboards from version-controlled files.

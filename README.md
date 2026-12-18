# Customer Churn Prediction | Arif Miah

A portfolio-oriented customer retention risk scoring system using a CatBoost classifier, a saved scikit-learn preprocessing pipeline, FastAPI and Streamlit.

## Dataset and measured model performance

[Customer Churn Prediction Business Dataset](https://www.kaggle.com/datasets/miadul/customer-churn-prediction-business-dataset) — synthetic, 10,000 customers, 32 columns, 10.21% churn. Training removed customer ID, country and city; 28 features remain. Reported metrics supplied by the notebook owner:

| Test metric | Value |
|---|---:|
| ROC-AUC | 0.8106358 |
| Average precision | 0.3348892 |
| Recall | 0.8431373 |
| Precision | 0.2439716 |
| F1 | 0.3784378 |
| Accuracy | 0.7175 |
| Threshold | 0.511179987 |

CatBoost was selected by stratified five-fold training cross-validation using average precision; hyperparameters and threshold were chosen on training data. The 20% test set is held out. This project does not establish real-world performance or calibration. The inferred confusion matrix assumes the 2,000-row test set: TN=1263, FP=533, FN=32, TP=172.

## Setup (Windows / Anaconda Prompt)

Extract the project, open the folder in VS Code, and run from the project directory:

```powershell
conda create -n churn-ai python=3.13 -y
conda activate churn-ai
python -m pip install -r requirements.txt
code .
```

The notebook reported Python 3.13.18 and the ML package versions pinned in requirements.txt. Match the reported environment as closely as possible. If the versions are unavailable for Windows, use the provided Linux Docker setup or export the model from a compatible Kaggle environment without changing dependencies arbitrarily.

## Copy model artifacts from Kaggle

Unzip your existing churn_model_artifacts.zip. Copy:

- churn_model.joblib, feature_schema.json, model_info.json → models/
- metrics.json, model_comparison.csv, feature_importance.csv, best_params.json, confusion_matrix.png, evaluation_curves.png, feature_importance.png → results/

The training data and trained model are deliberately not included in this download. Only load trusted locally generated joblib artifacts; loading untrusted files can execute arbitrary code. The backend uses the exported threshold, not the default 0.5.

## Run the API and dashboard

In terminal 1:

```powershell
conda activate churn-ai
python -m uvicorn api.main:app --reload --port 8000
```

Open http://localhost:8000/docs (Swagger). GET /health must succeed. GET /schema shows the trained fields and categories.

In terminal 2:

```powershell
conda activate churn-ai
python -m streamlit run app.py
```

Open http://localhost:8501. Choose Overview, Single prediction, Batch prediction or Model insights. The CSV template is generated from your actual model schema. Batch predictions allow 1–1,000 rows per upload.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests create a tiny independent fitted pipeline and cover schema loading, single predictions, rejected inputs and batch predictions. They do not validate your CatBoost artifact. After placing the model files, also run the integration smoke test below.

```powershell
python smoke_test.py
```

## Docker

After adding the artifact files:

```powershell
docker compose up --build
```

API: http://localhost:8000/docs — dashboard: http://localhost:8501. If dashboard initially reports unavailable API, wait for API startup and refresh. Docker is optional on a low-memory laptop.

## Portfolio and deployment

Commit source, metrics and reports plus your Kaggle notebook link; the .gitignore excludes model binaries by default. Add the trained model deliberately via your host's artifact storage. To deploy, run API and dashboard as separate services, supply the artifacts to each, and configure CHURN_API_URL for the dashboard. Add authentication, logging, monitoring, rate limiting and secure artifact storage before using private customer records or exposing the API publicly. This project is a local demo, not a verified production deployment.

## Limitations

The dataset is synthetic, geography mismatches were excluded, feature collection timestamps must precede churn, and weighted model scores are not calibrated probabilities. High recall comes with many false alerts. Customer data should be handled privately. Group-level fairness, real-world validation and cost-based threshold analysis are still needed.

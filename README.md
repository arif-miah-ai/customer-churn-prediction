
## Live Deployment

- [Live Streamlit Dashboard](https://customer-churn-prediction-arif.streamlit.app/)
- [FastAPI Swagger Documentation](https://customer-churn-prediction-7j8d.onrender.com/docs)
- [API Health Check](https://customer-churn-prediction-7j8d.onrender.com/health)
- [Trained Model Release](https://github.com/arif-miah-ai/customer-churn-prediction/releases/tag/v1.0.0)

### Deployment Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Community Cloud]
    B <-->|HTTPS REST API| C[FastAPI - Render Cloud]
    C --> D[Scikit-learn Preprocessing]
    D --> E[CatBoost Model]
    F[GitHub Model Release] -->|Build-time Download| C
```

### Deployment Status

- Local development: Completed
- Model artifact versioning: Completed
- Render FastAPI deployment: Completed
- Streamlit Community Cloud deployment: Completed
- Live single prediction testing: Passed

This application is a synthetic-data portfolio demonstration.
Free cloud hosting may introduce cold-start delays.
It is not a validated production system.

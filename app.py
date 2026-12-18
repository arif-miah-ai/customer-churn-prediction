import json
import hashlib
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
API = os.getenv("CHURN_API_URL", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="Churn Intelligence", page_icon="📊", layout="wide")
st.title("Churn Intelligence")
st.caption("Customer retention analytics • Synthetic-data portfolio demonstration")


def call(method, path, **kwargs):
    response = requests.request(method, API + path, timeout=45, **kwargs)
    if not response.ok:
        raise ValueError(f"API {response.status_code}: {response.text}")
    return response.json()


try:
    health = call("GET", "/health")
    schema = call("GET", "/schema")
except (requests.RequestException, ValueError) as exc:
    st.error(f"Start the FastAPI service and check your model files. {exc}")
    st.stop()

st.sidebar.success(f"API connected • {health['model']}")
st.sidebar.metric("Decision threshold", f"{health['threshold']:.1%}")
page = st.sidebar.radio("Workspace", ["Overview", "Single prediction", "Batch prediction", "Model insights"])
fields = schema["fields"]
features = schema["features"]

if page == "Overview":
    st.header("Retention overview")
    path = ROOT / "results" / "metrics.json"
    if path.exists():
        metrics = json.loads(path.read_text())
        for row, keys in enumerate([["roc_auc", "recall", "average_precision"], ["precision", "f1_score", "accuracy"]]):
            cols = st.columns(3)
            for col, key in zip(cols, keys):
                if key in metrics:
                    col.metric(key.replace("_", " ").upper(), f"{metrics[key]:.2%}")
    else:
        st.info("Copy metrics.json to results/ to display your measured evaluation.")
    st.warning("Demonstration only: trained on synthetic data. Risk scores are not calibrated real-world probabilities.")
    st.write("Use single prediction to review a customer, or batch prediction to screen a CSV.")

elif page == "Single prediction":
    st.header("Customer risk assessment")
    with st.form("customer"):
        payload = {}
        cols = st.columns(3)
        for i, feature in enumerate(features):
            info = fields[feature]
            with cols[i % 3]:
                label = feature.replace("_", " ").title()
                if info["type"] == "number":
                    payload[feature] = st.number_input(label, value=float(info["default"]), key=feature)
                else:
                    payload[feature] = st.selectbox(label, info["values"], key=feature)
        submitted = st.form_submit_button("Predict churn risk", type="primary")
    if submitted:
        try:
            result = call("POST", "/predict", json=payload)
            a, b = st.columns(2)
            a.metric("Churn risk score", f"{result['risk_score']:.1%}")
            b.metric("Threshold", f"{result['threshold']:.1%}")
            st.progress(float(result["risk_score"]))
            if result["prediction"]:
                st.warning("Churn risk detected — review service and engagement history.")
            else:
                st.success("Below decision threshold — continue monitoring.")
            st.caption("Score is not a calibrated probability; no causal or individual explanation is implied.")
        except (requests.RequestException, ValueError) as exc:
            st.error(str(exc))

elif page == "Batch prediction":
    st.header("Batch customer scoring")
    template = {f: fields[f].get("default", (fields[f].get("values") or [""])[0]) for f in features}
    st.download_button("Download CSV template", pd.DataFrame([template]).to_csv(index=False), "customer_template.csv", "text/csv")
    uploaded = st.file_uploader("Upload up to 1,000 customers", type="csv")
    if uploaded:
        try:
            file_key = hashlib.sha256(uploaded.getvalue()).hexdigest()
            df = pd.read_csv(uploaded, dtype={f: "string" for f in features if fields[f]["type"] == "category"})
            missing = set(features) - set(df.columns)
            if missing:
                raise ValueError(f"Missing fields: {sorted(missing)}")
            if not 1 <= len(df) <= 1000:
                raise ValueError("Upload 1–1,000 rows.")
            st.dataframe(df.head(), use_container_width=True)
            if st.button("Score customers", type="primary"):
                clean = df[features].astype(object).where(pd.notna(df[features]), None)
                result = call("POST", "/predict/batch", json={"customers": clean.to_dict("records")})
                scores = pd.DataFrame(result["predictions"])
                scored = pd.concat([df.reset_index(drop=True), scores.add_prefix("churn_")], axis=1)
                st.session_state["batch_result"] = (file_key, scored, int(scores["prediction"].sum()))
            stored = st.session_state.get("batch_result")
            if stored and stored[0] == file_key:
                _, scored, count = stored
                st.metric("Flagged customers", count)
                st.dataframe(scored, use_container_width=True)
                st.download_button("Download scored CSV", scored.to_csv(index=False), "churn_predictions.csv", "text/csv")
        except (requests.RequestException, ValueError, TypeError) as exc:
            st.error(str(exc))

else:
    st.header("Model insights")
    for name in ["model_comparison.csv", "feature_importance.csv"]:
        path = ROOT / "results" / name
        if path.exists():
            st.subheader(name.replace(".csv", "").replace("_", " ").title())
            data = pd.read_csv(path)
            st.dataframe(data, use_container_width=True)
    for name in ["confusion_matrix.png", "evaluation_curves.png", "feature_importance.png"]:
        path = ROOT / "results" / name
        if path.exists():
            st.image(str(path), caption=name.replace("_", " ").replace(".png", ""))
    st.caption("Permutation importance measures predictive usefulness, not causal effects.")

from src.inference import ChurnPredictor

model = ChurnPredictor()
record = {
    name: info["default"] if info["type"] == "number" else info["values"][0]
    for name, info in model.schema.items()
}
result = model.predict_many([record])[0]
assert 0 <= result["risk_score"] <= 1
print("Actual artifact inference succeeded:", result)

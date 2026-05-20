from flask import Flask, request, jsonify
from transformers import pipeline
from waitress import serve

app = Flask(__name__)

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

@app.route("/")
def home():
    return jsonify({"message": "Model service is running!"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    text = data["text"]
    result = classifier(text)

    return jsonify({
        "input": text,
        "prediction": result
    })

if __name__ == "__main__":
    serve(app, host="0.0.0.0", port=5000)

"""Meme kanseri tümör sınıflandırma — Flask web uygulaması.

Çalıştırma:
    pip install -r requirements.txt
    python train_model.py      # model.joblib yoksa
    python app.py              # http://127.0.0.1:5000
"""
import math
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")

if not os.path.exists(MODEL_PATH):
    raise SystemExit("model.joblib bulunamadı. Önce 'python train_model.py' komutunu çalıştırın.")

bundle = joblib.load(MODEL_PATH)
MODEL = bundle["model"]
FEATURES = bundle["features"]          # [(ad, Türkçe etiket, birim), ...]
RANGES = bundle["ranges"]
CLASS_NAMES = bundle["class_names"]

# Arayüzdeki "örnek doldur" düğmeleri için veri setinden iki gerçek örnek
SAMPLES = {
    "iyi": [13.08, 15.71, 85.63, 520.0, 0.1075, 0.127, 0.04568, 0.0311, 0.1967, 0.06811],
    "kotu": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871],
}

app = Flask(__name__)
app.json.ensure_ascii = False


def validate(form):
    """Form verisini doğrular. (değerler, hatalar) döndürür; hatalar alan adı -> mesaj."""
    values, errors = {}, {}
    for name, label, _unit in FEATURES:
        raw = (form.get(name) or "").strip().replace(",", ".")
        if raw == "":
            errors[name] = f"'{label}' alanı boş bırakılamaz."
            continue
        try:
            val = float(raw)
        except ValueError:
            errors[name] = f"'{label}' için sayısal bir değer girin (örn. 14.2)."
            continue
        if math.isnan(val) or math.isinf(val):
            errors[name] = f"'{label}' geçerli bir sayı olmalıdır."
            continue
        r = RANGES[name]
        if val < 0:
            errors[name] = f"'{label}' negatif olamaz."
        elif not (r["min"] <= val <= r["max"]):
            errors[name] = (f"'{label}' için {val:g} değeri beklenen aralığın dışında "
                            f"({r['min']:g} – {r['max']:g}). Ölçümü kontrol edin.")
        values[name] = val
    return values, errors


def predict(values):
    X = pd.DataFrame([[values[n] for n, _, _ in FEATURES]], columns=[n for n, _, _ in FEATURES])
    proba = MODEL.predict_proba(X)[0]          # [P(kötü huylu), P(iyi huylu)]
    cls = int(proba.argmax())
    return {
        "sinif": CLASS_NAMES[cls],
        "sinif_kodu": cls,
        "olasilik_kotu_huylu": round(float(proba[0]) * 100, 1),
        "olasilik_iyi_huylu": round(float(proba[1]) * 100, 1),
        "guven": round(float(proba.max()) * 100, 1),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result, errors, form = None, {}, {}
    if request.method == "POST":
        form = request.form.to_dict()
        values, errors = validate(form)
        if not errors:
            result = predict(values)
    return render_template("index.html", features=FEATURES, ranges=RANGES, form=form,
                           errors=errors, result=result, samples=SAMPLES,
                           metrics=bundle["metrics"], model_name=bundle["model_name"])


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API: {"mean radius": 14.1, ...} gönderin."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"hata": "Geçerli bir JSON nesnesi gönderin."}), 400
    values, errors = validate({k: str(v) for k, v in data.items()})
    if errors:
        return jsonify({"hata": "Girdi doğrulanamadı.", "alanlar": errors}), 422
    return jsonify(predict(values))


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))

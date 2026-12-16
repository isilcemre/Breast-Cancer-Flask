# Meme Tümörü Sınıflandırıcı (BMT 436 – Ödev 2)

Breast Cancer Wisconsin (Diagnostic) veri seti üzerinde eğitilen Rastgele Orman modelini
Flask ile web uygulamasına dönüştüren proje.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt
python train_model.py   # modeli eğitir, model.joblib dosyasını oluşturur
python app.py           # http://127.0.0.1:5000
```

## Dosyalar

- `train_model.py` – 3 modeli karşılaştırır, Rastgele Orman'ı eğitip `model.joblib` olarak kaydeder
- `app.py` – Flask uygulaması (form + `/api/predict` JSON uç noktası, girdi doğrulama)
- `templates/index.html`, `static/style.css` – arayüz
- `metrics.json` – model karşılaştırma sonuçları

## API örneği

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
  -d '{"mean radius":17.99,"mean texture":10.38,"mean perimeter":122.8,"mean area":1001,
       "mean smoothness":0.1184,"mean compactness":0.2776,"mean concavity":0.3001,
       "mean concave points":0.1471,"mean symmetry":0.2419,"mean fractal dimension":0.07871}'
```

Not: Bu uygulama bir ders ödevidir; tıbbi teşhis aracı değildir.

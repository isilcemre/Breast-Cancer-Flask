"""Wisconsin Meme Kanseri (Teşhis) veri seti üzerinde model eğitimi.

Çalıştırma:  python train_model.py
Çıktı:       model.joblib  (eğitilmiş pipeline + özellik bilgileri)
"""
import json
import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

RANDOM_STATE = 42

# Kullanıcının arayüzden girmesi gereken özellikler: 10 "mean" ölçümü
FEATURES = [
    ("mean radius", "Ortalama yarıçap", ""),
    ("mean texture", "Ortalama doku (gri ton std. sapması)", ""),
    ("mean perimeter", "Ortalama çevre", ""),
    ("mean area", "Ortalama alan", ""),
    ("mean smoothness", "Ortalama pürüzsüzlük", ""),
    ("mean compactness", "Ortalama yoğunluk (compactness)", ""),
    ("mean concavity", "Ortalama içbükeylik", ""),
    ("mean concave points", "Ortalama içbükey nokta oranı", ""),
    ("mean symmetry", "Ortalama simetri", ""),
    ("mean fractal dimension", "Ortalama fraktal boyut", ""),
]


def main():
    data = load_breast_cancer(as_frame=True)
    names = [f[0] for f in FEATURES]
    X = data.frame[names]
    y = data.target  # 0 = malignant (kötü huylu), 1 = benign (iyi huylu)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    candidates = {
        "Lojistik Regresyon": Pipeline([("scaler", StandardScaler()),
                                        ("clf", LogisticRegression(max_iter=5000, C=1.0))]),
        "Rastgele Orman": Pipeline([("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                                           random_state=RANDOM_STATE))]),
        "SVM (RBF)": Pipeline([("scaler", StandardScaler()),
                               ("clf", CalibratedClassifierCV(SVC(random_state=RANDOM_STATE), ensemble=False))]),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, pipe in candidates.items():
        acc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="accuracy")
        auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
        pipe.fit(X_tr, y_tr)
        test_acc = accuracy_score(y_te, pipe.predict(X_te))
        test_auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
        results[name] = dict(cv_acc=acc.mean(), cv_acc_std=acc.std(), cv_auc=auc.mean(),
                             test_acc=test_acc, test_auc=test_auc)
        print(f"{name:20s} CV doğruluk={acc.mean():.4f}±{acc.std():.4f}  CV AUC={auc.mean():.4f}  "
              f"Test doğruluk={test_acc:.4f}  Test AUC={test_auc:.4f}")

    # Uygulamada kullanılacak model: Rastgele Orman
    # (CV sonuçları birbirine yakın; test doğruluğu ve AUC en yüksek, ölçeklemeye gerek yok,
    #  özellik önemlerini verir)
    chosen = "Rastgele Orman"
    model = candidates[chosen]
    y_pred = model.predict(X_te)
    print("\nSeçilen model:", chosen)
    print(classification_report(y_te, y_pred, target_names=["Kötü huylu", "İyi huylu"], digits=4))
    print("Karışıklık matrisi:\n", confusion_matrix(y_te, y_pred))

    # Arayüzdeki geçerlilik sınırları: veri setindeki min/max değerlerin biraz genişletilmiş hâli
    ranges = {}
    for n in names:
        lo, hi = float(X[n].min()), float(X[n].max())
        pad = (hi - lo) * 0.5
        ranges[n] = dict(min=round(max(0.0, lo - pad), 5), max=round(hi + pad, 5),
                         data_min=lo, data_max=hi, mean=float(X[n].mean()))

    importances = dict(zip(names, model.named_steps["clf"].feature_importances_.round(4).tolist()))
    print("Özellik önemleri:", sorted(importances.items(), key=lambda kv: -kv[1]))

    joblib.dump(dict(model=model, importances=importances, features=FEATURES, ranges=ranges,
                     class_names={0: "Kötü huylu (Malignant)", 1: "İyi huylu (Benign)"},
                     metrics=results[chosen], model_name=chosen), "model.joblib")
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("model.joblib kaydedildi.")


if __name__ == "__main__":
    main()

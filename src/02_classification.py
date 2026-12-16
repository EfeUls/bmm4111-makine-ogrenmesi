import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from preprocessing import (
    INCLUDE_PAGE_VALUES,
    OUTPUT_DIR,
    RANDOM_STATE,
    load_data,
    make_preprocessor,
    make_split_indices,
)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)


def make_pipeline(estimator):
    return Pipeline([("prep", make_preprocessor()), ("model", estimator)])


def select_operating_point(models, X_train, y_train, cv):
    """Ağırlık ve eşiği aynı katların kat dışı tahminleriyle karşılaştır."""
    folds = list(cv.split(X_train, y_train))
    thresholds = [i / 100 for i in range(5, 100, 5)]
    trials = []
    candidates = {}
    for name in ("Logistic Regression", "Random Forest"):
        for weight in (None, "balanced"):
            estimator = clone(models[name]).set_params(class_weight=weight)
            candidates[name, weight or "none"] = estimator
            probabilities = cross_val_predict(
                make_pipeline(estimator), X_train, y_train, cv=folds,
                method="predict_proba", n_jobs=-1,
            )[:, 1]
            for threshold in thresholds:
                predictions = probabilities >= threshold
                fold_scores = [
                    f1_score(y_train.iloc[val], predictions[val], zero_division=0)
                    for _, val in folds
                ]
                trials.append({
                    "Model": name, "Class weight": weight or "none",
                    "Threshold": threshold, "CV F1": np.mean(fold_scores),
                    "CV F1 SD": np.std(fold_scores),
                })
    results = pd.DataFrame(trials).sort_values(
        "CV F1", ascending=False, kind="stable"
    )
    results.to_csv(OUTPUT_DIR / "classification_threshold_cv.csv", index=False)
    best = results.iloc[0]
    return candidates[best["Model"], best["Class weight"]], best


def main():
    _, _, X, y_clf, _ = load_data()

    # 1. Eğitim / Test bölmesi (dengesiz sınıf dağılımını korumak için stratified)
    train_idx, test_idx = make_split_indices(y_clf)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y_clf.iloc[train_idx], y_clf.iloc[test_idx]
    print(f"Eğitim boyutu: {X_train.shape[0]}, Test boyutu: {X_test.shape[0]}")
    print(f"Eğitim pozitif oranı: %{y_train.mean()*100:.2f} | Test pozitif oranı: %{y_test.mean()*100:.2f}\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 2. ANN Mimari ve Hiperparametre Deneyi (YALNIZ eğitim kümesinde CV ile)
    print("=== ANN MİMARİ / HİPERPARAMETRE DENEYİ (5-Katlı CV) ===")
    ann_configs = {
        "ANN-1: (32,), alpha=1e-4": MLPClassifier(
            hidden_layer_sizes=(32,), alpha=1e-4, max_iter=300,
            early_stopping=True, random_state=RANDOM_STATE
        ),
        "ANN-2: (64, 32), alpha=1e-3": MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=300,
            early_stopping=True, random_state=RANDOM_STATE
        ),
        "ANN-3: (64, 32), alpha=1e-1": MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-1, max_iter=300,
            early_stopping=True, random_state=RANDOM_STATE
        ),
    }

    ann_rows = []
    best_ann_name = None
    best_ann_cv = -1.0

    for name, mlp in ann_configs.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", mlp)])
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring="f1", return_train_score=True, n_jobs=-1
        )
        mean_cv = scores["test_score"].mean()
        std_cv = scores["test_score"].std()
        mean_tr = scores["train_score"].mean()
        ann_rows.append({
            "ANN Ayarı": name,
            "CV Eğitim F1": round(mean_tr, 4),
            "CV Doğrulama F1": f"{mean_cv:.4f} ± {std_cv:.4f}",
        })
        if mean_cv > best_ann_cv:
            best_ann_cv = mean_cv
            best_ann_name = name

    print(pd.DataFrame(ann_rows).to_string(index=False))
    print(f"\nCV F1 skoruna göre seçilen ANN: {best_ann_name}\n")

    # 3. Nihai Modeller (Baseline + Logistic Regression + Random Forest + Seçilen ANN)
    models = {
        "Baseline (En Sık Sınıf)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
        ),
        f"ANN ({best_ann_name.split(':')[0]})": ann_configs[best_ann_name],
    }

    summary_rows = []
    detail_rows = []
    fitted_pipes = {}
    best_model_name = None
    best_model_cv = -1.0

    # Bütün seçimleri test tahminlerinden önce tamamla.
    scores = {
        name: cross_validate(make_pipeline(estimator), X_train, y_train, cv=cv,
                             scoring="f1", n_jobs=-1)["test_score"].mean()
        for name, estimator in models.items()
    }
    best_model_name = max(list(models)[1:], key=scores.__getitem__)
    best_model_cv = scores[best_model_name]
    thresholds = {}
    if not INCLUDE_PAGE_VALUES:
        tuned_model, best = select_operating_point(models, X_train, y_train, cv)
        if best["CV F1"] > best_model_cv:
            best_model_name = f'{best["Model"]} (ayarlı)'
            models[best_model_name] = tuned_model
            scores[best_model_name] = best["CV F1"]
            thresholds[best_model_name] = best["Threshold"]
            print(f"Seçilen ağırlık: {best['Class weight']}; eşik: {best['Threshold']:.2f}")

    for name, estimator in models.items():
        pipe = make_pipeline(estimator)
        cv_f1 = scores[name]
        # Tüm eğitim kümesinde fit et, son değerlendirmeyi test kümesinde yap
        pipe.fit(X_train, y_train)
        if name in thresholds:
            y_tr_pred = pipe.predict_proba(X_train)[:, 1] >= thresholds[name]
            y_te_pred = pipe.predict_proba(X_test)[:, 1] >= thresholds[name]
        else:
            y_tr_pred = pipe.predict(X_train)
            y_te_pred = pipe.predict(X_test)
        if name == best_model_name:
            y_best_pred = y_te_pred

        tr_f1 = f1_score(y_train, y_tr_pred, zero_division=0)
        te_f1 = f1_score(y_test, y_te_pred, zero_division=0)

        summary_rows.append({
            "Model": name,
            "CV (F1)": round(cv_f1, 4),
            "Eğitim (F1)": round(tr_f1, 4),
            "Test (F1)": round(te_f1, 4),
        })

        detail_rows.append({
            "Model": name,
            "Test Accuracy": round(accuracy_score(y_test, y_te_pred), 4),
            "Test Precision": round(precision_score(y_test, y_te_pred, zero_division=0), 4),
            "Test Recall": round(recall_score(y_test, y_te_pred, zero_division=0), 4),
            "Test F1": round(te_f1, 4),
            "Eğitim Accuracy": round(accuracy_score(y_train, y_tr_pred), 4),
        })

    print("=== SINIFLANDIRMA ÖZET TABLOSU (RAPOR FORMATI - F1) ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    summary_path = OUTPUT_DIR / "classification_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"Özet tablo kaydedildi: {summary_path}")

    print("\n=== DETAYLI METRİKLER ===")
    print(pd.DataFrame(detail_rows).to_string(index=False))
    details_path = OUTPUT_DIR / "classification_metrics.csv"
    pd.DataFrame(detail_rows).to_csv(details_path, index=False, encoding="utf-8-sig")
    print(f"Detaylı metrikler kaydedildi: {details_path}")

    # 4. CV'ye göre en iyi modelin Karmaşıklık Matrisi (Test Kümesi)
    cm = confusion_matrix(y_test, y_best_pred)

    print(f"\n=== EN İYİ MODEL ({best_model_name}) TEST KARMAŞIKLIK MATRİSİ ===")
    print(pd.DataFrame(
        cm,
        index=["Gerçek: 0 (Almadı)", "Gerçek: 1 (Aldı)"],
        columns=["Tahmin: 0", "Tahmin: 1"]
    ))

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Almadı (0)", "Aldı (1)"])
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Karmaşıklık Matrisi - {best_model_name} (Test)")
    plt.tight_layout()
    out_path = OUTPUT_DIR / "classification_confusion_matrix.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"\nGrafik kaydedildi: {out_path}")


if __name__ == "__main__":
    main()

"""Rapordaki ek ANN-3 ağırlık ve eşik karşılaştırmasını yeniden üretir."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.utils.class_weight import compute_sample_weight

from preprocessing import (
    INCLUDE_PAGE_VALUES, OUTPUT_DIR, RANDOM_STATE,
    load_data, make_preprocessor, make_split_indices,
)


def fit_model(X, y, weighted):
    model = make_pipeline(
        make_preprocessor(),
        MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.1,
                      max_iter=300, early_stopping=True, random_state=RANDOM_STATE),
    )
    if weighted:
        return model.fit(X, y, mlpclassifier__sample_weight=compute_sample_weight("balanced", y))
    return model.fit(X, y)


def main():
    if INCLUDE_PAGE_VALUES:
        raise SystemExit("Bu deney için ML_INCLUDE_PAGE_VALUES=0 kullanın.")
    _, _, X, y, _ = load_data()
    train, test = make_split_indices(y)
    X_train, y_train = X.iloc[train], y.iloc[train]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
                 .split(X_train, y_train))
    trials = []
    for weighted in (False, True):
        probs = [
            fit_model(X_train.iloc[t], y_train.iloc[t], weighted)
            .predict_proba(X_train.iloc[v])[:, 1]
            for t, v in folds
        ]
        for i in range(5, 100, 5):
            threshold = i / 100
            score = np.mean([
                f1_score(y_train.iloc[v], p >= threshold, zero_division=0)
                for (_, v), p in zip(folds, probs)
            ])
            trials.append((score, threshold, weighted))
    score, threshold, weighted = max(trials)
    model = fit_model(X_train, y_train, weighted)
    pred = model.predict_proba(X.iloc[test])[:, 1] >= threshold
    cm = confusion_matrix(y.iloc[test], pred)
    print(f"CV F1={score:.4f}, eşik={threshold:.2f}, dengeli ağırlık={weighted}")
    print(f"Test F1={f1_score(y.iloc[test], pred):.4f}\n{cm}")
    ax = ConfusionMatrixDisplay(cm, display_labels=["Almadı (0)", "Aldı (1)"]).plot(
        cmap="Blues", values_format="d").ax_
    ax.set(title="ANN-3 karşılaştırması (PageValues hariç)", xlabel="Tahmin", ylabel="Gerçek")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "classification_ann3_comparison.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()

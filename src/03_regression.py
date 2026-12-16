import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from preprocessing import (
    OUTPUT_DIR,
    RANDOM_STATE,
    load_data,
    make_preprocessor,
    make_split_indices,
)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    return mae, mse, rmse, r2


def main():
    _, _, X, y_clf, y_reg = load_data()

    # 1. Eğitim / Test bölmesi (sızıntısız)
    # Sınıflandırmayla aynı, stratified satır bölmesini kullan.
    train_idx, test_idx = make_split_indices(y_clf)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y_reg.iloc[train_idx], y_reg.iloc[test_idx]
    print(f"Eğitim boyutu: {X_train.shape[0]}, Test boyutu: {X_test.shape[0]}\n")

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 2. Modeller (Baseline + Doğrusal + Ağaç Toplulukları)
    models = {
        "Baseline (Ortalama)": DummyRegressor(strategy="mean"),
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }

    report_rows = []
    best_model_name = None
    best_cv_rmse = float("inf")
    best_test_preds = None

    for name, estimator in models.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", estimator)])

        # Yalnız eğitim kümesinde CV (birincil ölçüt: RMSE)
        cv_scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        cv_rmse = -cv_scores["test_score"].mean()

        # Eğitim kümesinde fit, test kümesinde tek seferlik nihai değerlendirme
        pipe.fit(X_train, y_train)
        y_tr_pred = pipe.predict(X_train)
        y_te_pred = pipe.predict(X_test)

        tr_mae, tr_mse, tr_rmse, tr_r2 = regression_metrics(y_train, y_tr_pred)
        te_mae, te_mse, te_rmse, te_r2 = regression_metrics(y_test, y_te_pred)

        if name != "Baseline (Ortalama)" and cv_rmse < best_cv_rmse:
            best_cv_rmse = cv_rmse
            best_model_name = name
            best_test_preds = y_te_pred

        report_rows.append({
            "Model": name,
            "CV (RMSE)": round(cv_rmse, 2),
            "MAE (Eğt/Test)": f"{tr_mae:.2f} / {te_mae:.2f}",
            "MSE (Eğt/Test)": f"{tr_mse:.0f} / {te_mse:.0f}",
            "RMSE (Eğt/Test)": f"{tr_rmse:.2f} / {te_rmse:.2f}",
            "R2 (Eğt/Test)": f"{tr_r2:.4f} / {te_r2:.4f}",
            "MAPE": "— (0 değer var)",
        })

    print("=== REGRESYON ÖZET TABLOSU (Eğitim / Test) ===")
    print(pd.DataFrame(report_rows).to_string(index=False))
    summary_path = OUTPUT_DIR / "regression_summary.csv"
    pd.DataFrame(report_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"Özet tablo kaydedildi: {summary_path}")
    print(f"\nCV RMSE'ye göre en iyi model: {best_model_name} (CV RMSE = {best_cv_rmse:.2f})")

    # 3. Gerçek - Tahmin Grafiği (En İyi Model, Test Kümesi)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(y_test, best_test_preds, alpha=0.35, s=18, edgecolor="none")
    max_val = max(y_test.max(), best_test_preds.max())
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="İdeal Doğru (y = x)")
    ax.set_xlabel("Gerçek ProductRelated_Duration (saniye)")
    ax.set_ylabel("Tahmin Edilen ProductRelated_Duration (saniye)")
    ax.set_title(f"Gerçek vs. Tahmin Grafiği - {best_model_name} (Test)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()

    out_path = OUTPUT_DIR / "regression_actual_vs_pred.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


if __name__ == "__main__":
    main()

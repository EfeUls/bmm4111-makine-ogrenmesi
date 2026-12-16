import pandas as pd
from preprocessing import load_data, NUM_COLS, CAT_COLS, OUTPUT_DIR

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)


def main():
    df_raw, df, X, y_clf, y_reg = load_data()

    print("=== 1. GENEL VERİ KALİTESİ ===")
    print(f"Ham veri boyutu       : {df_raw.shape[0]} satır, {df_raw.shape[1]} sütun")
    print(f"Toplam eksik değer    : {df_raw.isna().sum().sum()}")
    print(f"Tekrarlı satır sayısı : {df_raw.duplicated().sum()}")
    print(f"Temizlenmiş boyut     : {df.shape[0]} satır, {df.shape[1]} sütun")
    print(f"Ortak özellik sayısı  : {X.shape[1]} ({len(NUM_COLS)} sayısal, {len(CAT_COLS)} kategorik)\n")

    print("=== 2. SINIFLANDIRMA HEDEFİ (Revenue) DAĞILIMI ===")
    counts = y_clf.value_counts()
    ratios = (y_clf.value_counts(normalize=True) * 100).round(2)
    for cls in counts.index:
        print(f"Sınıf {cls}: {counts[cls]:5d} gözlem (%{ratios[cls]:.2f})")

    print("\n=== 3. REGRESYON HEDEFİ (ProductRelated_Duration) ÖZETİ ===")
    print(y_reg.describe().round(2))
    zero_count = (y_reg == 0).sum()
    print(f"Değeri 0 olan gözlem  : {zero_count} (%{(y_reg == 0).mean() * 100:.2f})")
    print("Not: Hedef 0 değeri aldığı için regresyonda MAPE tanımsız/yanıltıcı olur.\n")

    print("=== 4. SAYISAL ÖZELLİKLER ÖZET İSTATİSTİKLERİ ===")
    stats = X[NUM_COLS].describe().T[["min", "25%", "50%", "75%", "mean", "std", "max"]].round(2)
    print(stats)

    print("\n=== 5. AYKIRI DEĞERLER (IQR TANISI; OTOMATİK SİLME YOK) ===")
    outlier_rows = []
    for col in NUM_COLS:
        q1 = X[col].quantile(0.25)
        q3 = X[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = ((X[col] < lower) | (X[col] > upper)).sum()
        print(f"{col:25s}: {n_out:5d} aykırı değer (%{n_out / len(X) * 100:.2f})")
        outlier_rows.append({
            "Özellik": col,
            "IQR Alt Sınır": lower,
            "IQR Üst Sınır": upper,
            "Aykırı Sayısı": n_out,
            "Aykırı Yüzdesi": n_out / len(X) * 100,
        })
    pd.DataFrame(outlier_rows).to_csv(
        OUTPUT_DIR / "eda_outlier_summary.csv", index=False, encoding="utf-8-sig"
    )
    print("IQR sınırları ve sayımları outputs/eda_outlier_summary.csv dosyasına yazıldı.")

    print("\n=== 6. KATEGORİK ÖZELLİKLER (BENZERSİZ DEĞERLER) ===")
    for col in CAT_COLS:
        uniq = X[col].unique()
        preview = ", ".join(uniq[:6]) + (" ..." if len(uniq) > 6 else "")
        print(f"{col:18s}: {len(uniq):2d} benzersiz değer -> [{preview}]")


if __name__ == "__main__":
    main()
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from preprocessing import CAT_COLS, NUM_COLS, OUTPUT_DIR, RANDOM_STATE, load_data

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)


def main():
    _, _, X, _, _ = load_data()

    # 1. Sadece sayısal davranış özelliklerini al ve ölçekle
    # (Yüksek kardinaliteli nominal kategorikler Öklid uzaklığını bozduğu için
    # uzaklık hesabına alınmaz; kümeleri yorumlarken profil analizinde incelenir.)
    X_num = X[NUM_COLS].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_num)

    # 2. Küme Sayısı (k) Seçimi: Dirsek (Inertia) ve Silhouette Analizi
    k_values = list(range(2, 9))
    inertias = []
    silhouettes = []
    silhouette_sample_size = min(3000, len(X_scaled))

    print("=== KÜME SAYISI (k) ANALİZİ ===")
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        # Keep the same fixed sample across k values; exact silhouette is
        # quadratic in the number of observations and can be much slower.
        sil = silhouette_score(
            X_scaled,
            labels,
            sample_size=silhouette_sample_size,
            random_state=RANDOM_STATE,
        )
        silhouettes.append(sil)
        print(
            f"k = {k} | Inertia (WCSS) = {km.inertia_:10.1f} | "
            f"Silhouette (n={silhouette_sample_size}) = {sil:.4f}"
        )

    scores_path = OUTPUT_DIR / "clustering_k_scores.csv"
    pd.DataFrame(
        {"k": k_values, "inertia": inertias, "silhouette_sampled": silhouettes}
    ).to_csv(scores_path, index=False, encoding="utf-8-sig")
    print(f"Küme sayısı karşılaştırması kaydedildi: {scores_path}")

    # Dirsek ve Silhouette grafiğini kaydet
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(k_values, inertias, marker="o")
    axes[0].set_title("Dirsek Yöntemi (Elbow)")
    axes[0].set_xlabel("Küme Sayısı (k)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(k_values, silhouettes, marker="o", color="darkorange")
    axes[1].set_title(f"Silhouette Skoru (n={silhouette_sample_size})")
    axes[1].set_xlabel("Küme Sayısı (k)")
    axes[1].set_ylabel("Ortalama Silhouette Skoru")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    eval_path = OUTPUT_DIR / "clustering_elbow_silhouette.png"
    plt.savefig(eval_path, dpi=300)
    plt.close()
    print(f"\nGrafik kaydedildi: {eval_path}")

    # Raporun sonundaki grafik sayfalarında her yöntemi ayrı ve okunaklı sun.
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.plot(k_values, inertias, marker="o")
    ax.set_title("Dirsek Yöntemi (Elbow)")
    ax.set_xlabel("Küme Sayısı (k)")
    ax.set_ylabel("Inertia (WCSS)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    elbow_path = OUTPUT_DIR / "clustering_elbow.png"
    plt.savefig(elbow_path, dpi=300)
    plt.close()
    print(f"Dirsek grafiği kaydedildi: {elbow_path}")

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.plot(k_values, silhouettes, marker="o", color="darkorange")
    ax.set_title(f"Silhouette Skoru (örneklem n={silhouette_sample_size})")
    ax.set_xlabel("Küme Sayısı (k)")
    ax.set_ylabel("Ortalama Silhouette Skoru")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    silhouette_path = OUTPUT_DIR / "clustering_silhouette.png"
    plt.savefig(silhouette_path, dpi=300)
    plt.close()
    print(f"Silhouette grafiği kaydedildi: {silhouette_path}")

    # 3. En yüksek örneklem silhouette değerine göre seçilen k ile nihai kümeleme
    best_silhouette_idx = max(range(len(silhouettes)), key=silhouettes.__getitem__)
    CHOSEN_K = k_values[best_silhouette_idx]
    print(
        f"\nSilhouette örneklemine göre seçilen k = {CHOSEN_K} "
        f"(skor = {silhouettes[best_silhouette_idx]:.4f})"
    )
    final_km = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=RANDOM_STATE)
    cluster_labels = final_km.fit_predict(X_scaled)

    clustered = X.copy()
    clustered["Cluster"] = cluster_labels

    print(f"\n=== SEÇİLEN k = {CHOSEN_K} İÇİN KÜME BÜYÜKLÜKLERİ ===")
    sizes = clustered["Cluster"].value_counts().sort_index()
    for c, cnt in sizes.items():
        print(f"Küme {c}: {cnt:5d} oturum (%{cnt / len(clustered) * 100:.2f})")
    sizes.rename("Gözlem Sayısı").to_frame().assign(
        Yüzde=lambda table: table["Gözlem Sayısı"] / len(clustered) * 100
    ).to_csv(OUTPUT_DIR / "cluster_sizes.csv", encoding="utf-8-sig")

    print("\n=== KÜME PROFİLLERİ (SAYISAL ÖZELLİK ORTALAMALARI) ===")
    numeric_profiles = clustered.groupby("Cluster")[NUM_COLS].mean().round(2)
    print(numeric_profiles)
    numeric_profiles.to_csv(
        OUTPUT_DIR / "cluster_numeric_profiles.csv", encoding="utf-8-sig"
    )

    print("\n=== KATEGORİK ÖZELLİKLERİN KÜME İÇİ DAĞILIMI (%) ===")
    categorical_rows = []
    for col in CAT_COLS:
        proportions = pd.crosstab(
            clustered["Cluster"], clustered[col], normalize="index"
        ) * 100
        print(f"\n{col}:")
        print(proportions.round(2))
        for cluster_id, row in proportions.iterrows():
            for category, percentage in row.items():
                categorical_rows.append({
                    "Cluster": cluster_id,
                    "Özellik": col,
                    "Kategori": category,
                    "Yüzde": percentage,
                })
    pd.DataFrame(categorical_rows).to_csv(
        OUTPUT_DIR / "cluster_categorical_profiles.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 4. 2B PCA Görselleştirmesi
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(7, 5))
    palette = plt.get_cmap("Dark2")
    for cluster_id in sorted(set(cluster_labels)):
        points = coords[cluster_labels == cluster_id]
        ax.scatter(points[:, 0], points[:, 1], color=palette(cluster_id),
                   s=12, alpha=0.5, label=f"Küme {cluster_id}")
    ax.set_xlabel(f"PCA 1 (%{pca.explained_variance_ratio_[0]*100:.1f} varyans)")
    ax.set_ylabel(f"PCA 2 (%{pca.explained_variance_ratio_[1]*100:.1f} varyans)")
    ax.set_title(f"K-Means Kümeleme Sonucu (k = {CHOSEN_K}, 2B PCA)")
    ax.legend(title="Küme etiketi", loc="best", framealpha=0.95)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    pca_path = OUTPUT_DIR / "clustering_pca_2d.png"
    plt.savefig(pca_path, dpi=300)
    plt.close()
    print(f"Grafik kaydedildi: {pca_path}")


if __name__ == "__main__":
    main()

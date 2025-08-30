"""Product Category Clustering (TF-IDF → SVD → MiniBatchKMeans)
Saves product-level clusters and simple metrics.
Usage:
    python -m src.clustering --raw data/NLP_Kaggle_Dataset.csv --out outputs
"""
from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

def build_product_text(g: pd.DataFrame, max_reviews: int = 10) -> str:
    cats = " ".join(g.get("categories", pd.Series([], dtype=str)).dropna().astype(str).unique()[:1])
    name = " ".join(g.get("name", pd.Series([], dtype=str)).dropna().astype(str).unique()[:1])
    revs = g.get("review_full", pd.Series([], dtype=str)).dropna().astype(str)
    sample = " ".join(revs.sample(min(max_reviews, len(revs)), random_state=42)) if len(revs) else ""
    return " ".join([cats, name, sample]).strip()

def main(raw: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(raw)
    prod = df.groupby("id").apply(build_product_text).rename("text_clean").reset_index()

    vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.8, max_features=50_000, dtype=np.float32)
    Xs = vec.fit_transform(prod["text_clean"].fillna(""))

    n_products, n_features = Xs.shape
    n_components = int(min(100, max(2, n_products - 1), max(2, n_features - 1)))
    svd = TruncatedSVD(n_components=n_components, random_state=0)
    Xp = svd.fit_transform(Xs)

    best = None; best_key = None; rows = []
    for k in [4,5,6]:
        km = MiniBatchKMeans(n_clusters=k, n_init=10, random_state=0, batch_size=2048)
        labels = km.fit_predict(Xp)
        if Xp.shape[0] > 8000:
            idx = np.random.RandomState(0).choice(Xp.shape[0], size=8000, replace=False)
            sil = float(silhouette_score(Xp[idx], labels[idx]))
        else:
            sil = float(silhouette_score(Xp, labels))
        ch = float(calinski_harabasz_score(Xp, labels))
        db = float(davies_bouldin_score(Xp, labels))
        rows.append({"k":k, "silhouette":sil, "calinski_harabasz":ch, "davies_bouldin":db})
        key = (sil, ch, -db)
        if best_key is None or key > best_key:
            best_key = key; best = (k, labels)

    k_best, labels_best = best
    prod["best_k"] = k_best
    prod["cluster"] = labels_best
    prod[["id","text_clean","cluster","best_k"]].to_csv(out/"product_clusters.csv", index=False)
    pd.DataFrame(rows).to_csv(out/"clustering_metrics.csv", index=False)
    print("Saved:", out/"product_clusters.csv")
    print("Saved:", out/"clustering_metrics.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    main(args.raw, args.out)

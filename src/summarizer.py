"""Review Summarization (Top-3 + Worst product per category, facts-first)
Usage:
    python -m src.summarizer --raw data/NLP_Kaggle_Dataset.csv --labels outputs/reviews_with_meta_categories_FINAL_v2.csv --out outputs
"""
from __future__ import annotations
from pathlib import Path
import argparse
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from .utils import clean_text, wilson_lower_bound

def _tfidf_terms(docs, top_k=5):
    docs = [clean_text(t) for t in docs if isinstance(t,str) and t.strip()]
    if not docs: return []
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=1, max_df=0.9)
    X = vec.fit_transform(docs)
    vocab = np.array(vec.get_feature_names_out())
    mean = np.asarray(X.mean(axis=0)).ravel()
    order = mean.argsort()[::-1]
    return [vocab[j] for j in order[:top_k]]

def main(raw: Path, labels: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(raw)
    lab_df = pd.read_csv(labels)[["id","meta_category"]].dropna().drop_duplicates("id")

    df = raw_df.merge(lab_df, on="id", how="left")
    df["reviews.rating"] = pd.to_numeric(df["reviews.rating"], errors="coerce")

    sections = []; summary = []

    for cat, g in df.dropna(subset=["meta_category"]).groupby("meta_category"):
        per_prod = []
        for _, sub in g.groupby("id"):
            ratings = sub["reviews.rating"].dropna()
            n = len(ratings); pos = int((ratings >= 4).sum())
            per_prod.append({
                "id": sub["id"].iloc[0],
                "name": sub["name"].dropna().astype(str).mode().iloc[0] if sub["name"].notna().any() else f"Product {sub['id'].iloc[0]}",
                "n_reviews": n,
                "avg_rating": float(ratings.mean()) if n else 0.0,
                "wilson": wilson_lower_bound(pos, n),
                "neg_texts": sub.loc[sub["reviews.rating"] <= 2, "review_full"].dropna().astype(str).tolist(),
                "all_texts": sub["review_full"].dropna().astype(str).tolist(),
            })
        per_prod = pd.DataFrame(per_prod).drop_duplicates("id")
        elig = per_prod[per_prod["n_reviews"] >= 10].copy()
        if elig.empty:
            elig = per_prod.sort_values("n_reviews", ascending=False).head(3)
        top3 = (elig.sort_values(["wilson","n_reviews"], ascending=[False, False])
                     .drop_duplicates("id").head(3).reset_index(drop=True))
        worst = (per_prod[per_prod["n_reviews"] >= 10]
                 .sort_values(["wilson","n_reviews"], ascending=[True, False]))
        worst = worst[~worst["id"].isin(top3["id"])]
        worst_row = worst.head(1).iloc[0] if len(worst) else None

        complaints = {r.id: _tfidf_terms(r.neg_texts, 5) for r in top3.itertuples(index=False)}
        distinct   = {r.id: _tfidf_terms(r.all_texts, 5) for r in top3.itertuples(index=False)}

        lines = [f"### {cat}\n", f"**Best picks in {cat}** — ranked by a Wilson score."]
        for i, r in enumerate(top3.itertuples(index=False), 1):
            diffs = ", ".join(distinct.get(r.id, [])[:4])
            comps = ", ".join(complaints.get(r.id, [])[:4])
            lines.append(f"{i}. **{r.name}** — avg {r.avg_rating:.2f} from {r.n_reviews} reviews (Wilson {r.wilson:.3f}).")
            if diffs: lines.append(f"   Notable strengths: {diffs}.")
            if comps: lines.append(f"   Common complaints: {comps}.")
        if worst_row is not None:
            lines.append(f"**Product to avoid:** {worst_row['name']} — avg {worst_row['avg_rating']:.2f} from {int(worst_row['n_reviews'])} reviews (Wilson {worst_row['wilson']:.3f}).")
        lines.append("\n---\n")
        sections.append("\n".join(lines))

        for rank, r in enumerate(top3.itertuples(index=False), 1):
            summary.append({"category": cat, "rank": rank, "product": r.name,
                            "avg_rating": round(r.avg_rating,3), "n_reviews": int(r.n_reviews),
                            "wilson": round(r.wilson,3)})

    md = out/"summarization.md"; csv = out/"top3_worst_per_category.csv"
    md.write_text("# Review Summaries by Category\n\n" + "\n".join(sections), encoding="utf-8")
    pd.DataFrame(summary).to_csv(csv, index=False)
    print("Saved:", md); print("Saved:", csv)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    main(args.raw, args.labels, args.out)

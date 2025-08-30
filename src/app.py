"""Gradio Web App — Product Review Insights
Tabs:
- Category Insights (Top-3 + article)
- Live Review Analysis (placeholder)
Run:
    python -m src.app
"""
from __future__ import annotations
from pathlib import Path
import gradio as gr
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW = DATA_DIR / "NLP_Kaggle_Dataset.csv"
LAB = (Path(__file__).resolve().parent.parent / "outputs" / "reviews_with_meta_categories_FINAL_v2.csv")       if (Path(__file__).resolve().parent.parent / "outputs" / "reviews_with_meta_categories_FINAL_v2.csv").exists()       else DATA_DIR / "reviews_with_meta_categories_FINAL_v2.csv"

if not RAW.exists() or not LAB.exists():
    raise FileNotFoundError("Missing CSVs. Place files under data/ or outputs/." )

# Merge minimal fields
raw = pd.read_csv(RAW)
lab = pd.read_csv(LAB)[["id","meta_category"]].dropna().drop_duplicates("id")
df = raw.merge(lab, on="id", how="left")

def compute_top3_text(cat: str) -> tuple[str, pd.DataFrame]:
    if not cat or cat not in df["meta_category"].dropna().unique():
        return "Select a category.", pd.DataFrame()
    g = df[df["meta_category"] == cat]
    # Quick aggregate by product
    agg = (g.groupby("id").agg(name=("name", "first"), rating=("reviews.rating","mean"), n=("reviews.rating","count"))
             .reset_index().rename(columns={"rating":"avg_rating","n":"n_reviews"}))
    # Fallback sort by #reviews
    top3 = agg.sort_values(["avg_rating","n_reviews"], ascending=[False, False]).head(3)
    text = [f"**Best picks in _{cat}_**"] + [f"{i+1}. {r.name} — avg {r.avg_rating:.2f} ({int(r.n_reviews)} reviews)"
                                               for i, r in enumerate(top3.itertuples(index=False))]
    tdf = top3.rename(columns={"name":"Product","avg_rating":"Avg rating","n_reviews":"# reviews"})[["Product","Avg rating","# reviews"]]
    return "\n".join(text), tdf

def category_insights(cat):
    md, tdf = compute_top3_text(cat)
    return md, tdf

def analyze_new_review(product, review, rating):
    return (f"**New Review**\n\n**Product:** {product}\n\n**Review:** {review}\n\n"
            f"**Rating (given):** {rating} / 5\n\n**Predicted sentiment:** (stub)\n\n"
            f"**Predicted cluster:** (stub)")

with gr.Blocks(theme=gr.themes.Base()) as demo:
    gr.Markdown("# Product Review Insights")
    with gr.Tab("Category Insights"):
        gr.Markdown("Explore the best and worst products by category. See a short article and a Top‑3 table.")
        cat_dd = gr.Dropdown(choices=sorted(df["meta_category"].dropna().unique()), label="Select a category")
        article_md = gr.Markdown()
        top3_df = gr.Dataframe(headers=["Product","Avg rating","# reviews"], interactive=False)
        cat_dd.change(fn=category_insights, inputs=cat_dd, outputs=[article_md, top3_df])

    with gr.Tab("Live Review Analysis"):
        gr.Markdown("Classify and cluster a new review (demo stubs).")
        with gr.Row():
            prod_tb = gr.Textbox(label="Product name")
            rev_tb  = gr.Textbox(label="Your review")
            rate_sl = gr.Slider(1, 5, step=1, label="Rating")
        submit_btn = gr.Button("Analyze")
        live_md = gr.Markdown()
        submit_btn.click(fn=analyze_new_review, inputs=[prod_tb, rev_tb, rate_sl], outputs=live_md)

if __name__ == "__main__":
    demo.launch()

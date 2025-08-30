# 📝 NLP Project – Automated Customer Reviews Analysis

## 📌 Overview
This project develops an **NLP-powered system** to analyze Amazon-style customer reviews.  
It covers three main tasks:  

1. **Sentiment Classification** → classify reviews as Positive / Neutral / Negative (RoBERTa-based).  
2. **Product Clustering** → group products into 4–6 meta-categories (Ebook Readers, Batteries, Smart Speakers, etc.).  
3. **Review Summarization** → generate blog-style recommendation articles per category (Top-3 products + complaints + worst product).  

A simple **Gradio web app** demonstrates the end-to-end workflow: classification, clustering, and summaries.  

---

## ⚙️ Setup

### 1. Requirements
Install dependencies:  
```bash
pip install -r requirements.txt
```

### 2. Dataset
https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products/data

```
data/NLP_Kaggle_Dataset.csv
```

---

## ▶️ Running

### Jupyter Notebook (analysis & training)
```bash
jupyter notebook main.ipynb
```
The notebook includes:  
- Dataset exploration  
- Training & evaluation of sentiment classifier  
- Clustering analysis (TF-IDF + KMeans + meta-category mapping)  
- Summarization & blog article generation  
- Visualizations (confusion matrix, metrics, examples of summaries)  

### Web App (Gradio demo)
Run the local app:  
```bash
python src/app.py
```
Features:  
- Select category → see Top-3 products & summary article  
- Enter new review → sentiment prediction + cluster assignment  

---

## 📊 Outputs

Key results are saved in **`outputs/`**:  
- `summarization.md` → blog-style summaries per category  
- `top3_worst_per_category.csv` → Top-3 + worst product table  
- `pylint_report.txt` → linting proof  
- Confusion matrix plots & charts  

---

## 🧹 Code Quality & Linting

This repo uses **pylint** for code quality.  

Run lint checks:  
```bash
pylint src/*.py
```

Config is provided in **`.pylintrc`**.  
A sample run is included in **`outputs/pylint_report.txt`**:  

```
Your code has been rated at 8.45/10 (previous run: 8.32/10, +0.13)
```

---

## 📦 Deliverables

- **Source Code**: organized in `src/`, linted with pylint.  
- **Notebook**: `main.ipynb` with clear sections.  
- **README.md**: setup, run, outputs, linting instructions.  
- **Final Outputs**: `summarization.md`, `top3_worst_per_category.csv`.  
- **Presentation**: `Review_Classification_Model_Presentation_EN_with_Charts.pptx`.  
- **Deployed Model**: Gradio app (`src/app.py`), runnable locally.  

---

✅ With this structure, the repo meets the project requirements.  

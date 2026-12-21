# Task A1 — Breast Cancer Diagnosis from Cell-Nucleus Measurements
AI-101 Introduction to Artificial Intelligence, The University of Lahore (Fall 2026) · Roll No. 70177223

| Item | File |
|---|---|
| Executed notebook (outputs saved) | `A1_notebook.ipynb` |
| Report (2 pages, double column) | `report/70177223_A1_Report.pdf` |
| Report source (LaTeX + generator) | `report/source/` |
| Figures | `figures/` |
| All numbers used in the report | `results/results.json` (+ CSV tables) |
| How to get the data | `data/README.md` |

## How to run
```bash
pip install -r A1_requirements.txt
jupyter nbconvert --to notebook --execute --inplace A1_notebook.ipynb   # ~1 minute on a laptop CPU, seed = 42
cd report/source && python build_report.py                              # rebuilds the report from results/results.json (needs pdflatex)
```

## Summary
Models: Logistic Regression, SVM (RBF), Random Forest, Gradient Boosting inside `Pipeline(StandardScaler -> model)`;
stratified 80/20 split; 5-fold stratified CV tuning on the training set only; test set used once; threshold study and correlated-feature ablation included.
AI use: see `AI_DISCLOSURE_A1.md`.

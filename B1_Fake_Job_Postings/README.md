# B1 | Detecting Fraudulent Job Postings

**Shoaib Akram ? 70177223 ? Section C ? Fall 2026**  
The University of Lahore, Department of Intelligent Systems  
AI-101 Introduction to Artificial Intelligence | Dr. Muhammad Awais

[Executed notebook](B1_notebook.ipynb) ? [PDF report](report/70177223_B1_Report.pdf) ? [AI disclosure and review](AI_DISCLOSURE_B1.md)

Use text and form metadata to identify potential scams for human review. EMSCAD contains 17,880 ads with 866 fraudulent labels. The cleaning rule removed 329 repeated inputs, leaving 17,551 distinct postings. See [data instructions](data/README.md) for source and checksum.

## Reproduction

Run from this directory in an isolated environment. The tested interpreter was Python 3.14.3. The default KaggleHub loader requires internet. The local run used JOB_DATA pointing to the downloaded official ZIP outside this directory.

```bash
python -m pip install -r B1_requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 B1_notebook.ipynb
python report/source/build_report.py
```

Use the Python report generator to rebuild the PDF and editable LaTeX export from the JSON and figures. Review narrative and error examples if changing the data or models.

## Held-out scores

The 70/15/15 stratified split uses seed 42. LR fits logistic probabilities, SVM learns a linear margin, and RF combines decision trees. Validation fraud F1 selects settings and thresholds, with average precision (AP) breaking ties. AP is the reported PR-AUC. ROC is ROC-AUC. The SVM row uses both feature types.

| Model | Accuracy | Precision | Recall | Fraud F1 | AP | ROC |
|---|---:|---:|---:|---:|---:|---:|
| Always real | 0.95139 | 0.00000 | 0.00000 | 0.00000 | 0.04861 | 0.50000 |
| LR | 0.98177 | 0.88462 | 0.71875 | 0.79310 | 0.87747 | 0.98444 |
| SVM | 0.98443 | 0.89189 | 0.77344 | 0.82845 | 0.88873 | 0.98292 |
| RF | 0.98215 | 0.85841 | 0.75781 | 0.80498 | 0.86463 | 0.96545 |
| structured | 0.95025 | 0.48936 | 0.53906 | 0.51301 | 0.52060 | 0.91106 |
| text | 0.98595 | 0.96907 | 0.73438 | 0.83556 | 0.88277 | 0.97734 |

**Why accuracy fails.** Predicting real for every test posting gives 95.14% accuracy with zero fraud recall and zero fraud F1. The original dataset is 95.16% genuine. Precision measures how many alerts are justified, and recall measures how many scams are caught.

**Does combining help?** Combined SVM F1 changed by +0.3154 compared with structured inputs and -0.0071 compared with text alone. Compared to text alone, combining improved AP by 0.0060 and recall by 0.0391, while precision fell by 0.0772. The text-only classifier gave slightly better test F1 at the selected cutoffs.

**Threshold and imbalance.** The combined SVM validation margin was 0.055202. Its test F1 was 0.8285 versus 0.8382 at zero. Alerts changed from 113 to 111, and detected fraud from 101 to 99. Validation improvements need not transfer to test. We kept the frozen margin. In LR, inverse weights raised recall but reduced precision at 0.5. Optimizing a threshold separately changes this balance.

**Which signals mattered?** Positive SVM terms included link, sales executive, administrative, income, money, hospital. Structured leaders included [location_us, ca, san mateo], [location_us, ca,], [industry_design], [industry_media production]. These are conditional associations. Place names may identify repeated templates. The training fraud rate was 17.86% without a company profile and 1.95% with one. Absence is a useful clue but cannot establish fraud.

**What went wrong?** The genuine tax clerk listing 12330 had a profile and logo. Oil and energy and the Houston location increased its score relative to a typical posting. Sales listing 13981 lacked both a logo and profile. The genuine senior finance consultant listing 4536 shared those omissions and had an accounting industry signal. The first two missed scams also lacked both markers. For those examples other inputs outweighed the missingness signals. The signed contributions in the table compare each row with the training mean.

A random split can retain related employers and templates. Test generalization with employer groups or later postings before relying on the system. Use alerts to prioritize human review and audit geographic errors.

## Files and references

- [Requirements](B1_requirements.txt) and [data guide](data/README.md)
- [Figures](figures/) with EDA, threshold, performance and interpretation charts
- [Results](results/) including [JSON](results/results.json), [ablation](results/ablation_results.csv), [search](results/hyperparameters.csv) and [examples](results/error_analysis.csv)
- [Report sources](report/source/) and [PDF](report/70177223_B1_Report.pdf)
- Shivam Bansal, [Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction), Kaggle, CC0.
- Pedregosa et al., [Scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html), JMLR 12 (2011).

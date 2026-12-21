# Task A3 | Dry Bean Variety Recognition from Shape Features

**Shoaib Akram | 70177223 | Section C | Fall 2026**  
The University of Lahore, Department of Intelligent Systems  
AI-101 Introduction to Artificial Intelligence | Dr. Muhammad Awais

[Executed notebook](A3_notebook.ipynb) ? [Two-page report](report/70177223_A3_Report.pdf) ? [Results](results/results.json) ? [AI use and review](AI_DISCLOSURE_A3.md)

Predict one of seven varieties from 16 measurements of each seed. The [data guide](data/README.md) covers official downloads, licensing, checksum and cleaning. The stratified 70/15/15 split uses seed 42. Training-only ANOVA ranks features for plots. Every scaler and PCA transform is fitted on training data.

## Reproduce locally

Run in this folder in a fresh environment. Python 3.14.3 was available locally. The requirements record the tested library versions. The default data loader needs internet. For a slow connection follow the offline instructions in the data guide.

```bash
python -m pip install -r A3_requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 A3_notebook.ipynb
python report/source/build_report.py
```

The generator reads JSON and PNGs and writes the PDF with ReportLab plus editable LaTeX. Edit the Python source before rebuilding. Check the narrative against new results after changing data, settings or versions.

## Held-out results

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| LR | 0.921752 | 0.935008 | 0.921879 |
| SVM | 0.921260 | 0.934994 | 0.921359 |
| RF | 0.918307 | 0.931066 | 0.918318 |
| MLP | 0.922244 | 0.935297 | 0.922135 |
| PC8 | 0.926673 | 0.938333 | 0.926511 |

LR is multinomial logistic regression, SVM uses an RBF kernel, RF combines decision trees and MLP uses a ReLU hidden layer. PC8 is a separate compression experiment with the validation-selected MLP.

**Which varieties were confused?** The full MLP confused Dermason with Sira 35 times and Sira with Dermason 45 times. These 80 mistakes account for just over half of its 158 errors. The middle 50% of compactness scores overlap from about 0.802 to 0.814. Area is useful on average but row 13463 (Dermason, area 40,358) and row 7775 (Sira, 39,639) fall between the two training medians and were mistaken for each other. These are plausible explanations, not causal tests.

**Did weighting help?** LR test Macro-F1 fell from 0.9350 to 0.9319 and accuracy from 92.18% to 91.68%. Bombay already had perfect precision and recall on 78 cases. Barbunya precision and recall also stayed unchanged. The smaller classes did not benefit.

**How many components?** The validation threshold was 0.9214. Four components scored 0.9066 and eight scored 0.9373, retaining 99.70% of the full MLP score. Eight was the first passing choice among 2, 4, 8 and 16. Its test Macro-F1 was 0.9383.

The MLP narrowly led the original models on validation. Its full-feature test Macro-F1 was 0.9353. Area and ConvexArea correlate at 0.99994, so several high-ranked features carry similar information. A single random split cannot show how well results transfer to new harvests. Repeated splits and independent images would test robustness.

## Files

- [Notebook](A3_notebook.ipynb) and [dependencies](A3_requirements.txt)
- [Data instructions](data/README.md) and [eight figures](figures/)
- [Results](results/) with candidate parameters, counts, descriptive statistics, per-class metrics, weighting and PCA tables. JSON includes reports and matrices in alphabetical label order.
- [Report source](report/source/) and [PDF](report/70177223_A3_Report.pdf)
- [Disclosure](AI_DISCLOSURE_A3.md) with required student checks

## References

Koklu and Ozkan (2020), [Dry Bean](https://doi.org/10.24432/C50S4B), CC BY 4.0, and [original paper](https://doi.org/10.1016/j.compag.2020.105507). Pedregosa et al. (2011), [Scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html).

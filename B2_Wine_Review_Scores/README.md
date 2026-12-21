# Task B2: Predicting Wine Critic Scores from Tasting Notes and Metadata

**Shoaib Akram | 70177223 | Section C | Fall 2026**  
The University of Lahore | Department of Intelligent Systems  
AI-101 Introduction to Artificial Intelligence | Dr. Muhammad Awais

[Executed notebook](B2_notebook.ipynb) ? [Two-page report](report/70177223_B2_Report.pdf) ? [Disclosure](AI_DISCLOSURE_B2.md)

Estimate Wine Enthusiast points from tasting language and metadata. The [data guide](data/README.md) covers the exact file, licence and checksum. After cleaning, 119,941 rows were split 80/10/10 with seed 42. Preprocessing learned only from training rows.

## Reproduce

Run in this directory using a fresh environment. Python 3.14.3 was used locally. Download through KaggleHub or set WINE_DATA as described in the data guide.

```bash
python -m pip install -r B2_requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 B2_notebook.ipynb
python report/source/build_report.py
```

The generator reads JSON and PNGs and writes a ReportLab PDF plus an editable LaTeX export. Review prose and interpretation if changing the experiment.

## Held-out results

The mean baseline predicts the training average. Ridge and SGD fit regularized linear functions. LightGBM uses boosted trees. Validation MAE ranks settings. The last two rows isolate one feature block of the winning Ridge family.

| Model or subset | MAE | RMSE | R-squared |
|---|---:|---:|---:|
| Mean | 2.52467 | 3.08635 | -0.000005 |
| Ridge | 1.16081 | 1.47390 | 0.771939 |
| SGD | 1.28652 | 1.64030 | 0.717538 |
| LightGBM | 1.34929 | 1.71679 | 0.690582 |
| metadata | 1.82519 | 2.29826 | 0.445490 |
| text | 1.31988 | 1.67554 | 0.705273 |

| Actual band | Test count | MAE |
|---|---:|---:|
| 80-84 | 1181 | 1.4227 |
| 85-89 | 6247 | 1.0358 |
| 90-94 | 4312 | 1.2293 |
| 95-100 | 255 | 1.8535 |

**1. Value of the note.** Metadata MAE was 1.8252. Adding tasting text reduced MAE by 0.6644 points (36.40%). Text alone scored 1.3199. Metadata includes variety, reviewer and winery in addition to price and origin. These comparisons measure incremental predictive information.

**2. Ridge associations.** The largest positive terms were barrel sample, gorgeous, superb, beautiful, stunning. Negative terms included lacks, odd, sour, strange, puckering. A coefficient multiplies the term's normalized TF-IDF value. A standard deviation of log price corresponded to +0.914 points. Country indicators included New Zealand (+1.215) and Turkey (-1.291). These regularized associations can reflect producer mix and reviewer preferences. They do not show that changing a price causes a higher rating.

**3. Extreme scores.** For actual 80-82 the mean estimate was 82.80 against 81.44. At 95+ it was 94.09 against 95.64. Rare extremes have less support and similar notes can carry different ratings. Squared loss favors conditional averages and regularization shrinks large effects, pulling both ends toward the middle. Overall mean residual was 0.017. Row 93782 (Riesling) received 94 versus 87.86 predicted. Row 99266 (Cortese) received 84 versus 89.87 predicted.

**4. Leakage.** After dropping the index, 9,983 exact copies and 47 further normalized repeats were excluded. Splitting first could give the model a near-identical training review for a test wine. This would tend to lower measured errors and raise R-squared. No score was calculated on a contaminated split.

**Conclusion.** Ridge minimized validation MAE and reached 1.1608 test MAE. The notes were written by the scorers, so this is a reconstruction exercise. A random split still allows related wines and producers across sets. Holding out wineries or vintages would test transfer.

## Files and references

- [Dependencies](B2_requirements.txt), [data](data/README.md), [figures](figures/) and [report sources](report/source/)
- [JSON results](results/results.json), [CSV tables](results/), [ablation](results/ablation_results.csv), [errors](results/error_analysis.csv)
- [Kaggle Wine Reviews](https://www.kaggle.com/datasets/zynicide/wine-reviews), CC BY-NC-SA 4.0. Pedregosa et al., Scikit-learn (2011). Ke et al., LightGBM (2017).

#!/usr/bin/env bash
# Run this from the ROOT of your cloned repository AI101-ML-Assignment-70177223
# after copying the folder A1_Breast_Cancer_Diagnosis/ into it.
set -e
F=A1_Breast_Cancer_Diagnosis
git add $F/data $F/A1_requirements.txt $F/README.md && git commit -m "A1: add folder README, data instructions and requirements"
git add $F/A1_notebook.ipynb                          && git commit -m "A1: add executed notebook (EDA, split, tuning, evaluation, threshold study)"
git add $F/figures                                    && git commit -m "A1: add EDA, ROC, threshold and confusion-matrix figures"
git add $F/results                                    && git commit -m "A1: add result tables (results.json and CSV files)"
git add $F/report/source                              && git commit -m "A1: add report LaTeX source and report generator"
git add $F/report/*.pdf                               && git commit -m "A1: add final two-page report PDF"
# append the A1 AI-disclosure section to the repository-level AI_DISCLOSURE.md
cat $F/AI_DISCLOSURE_A1.md >> AI_DISCLOSURE.md && git add AI_DISCLOSURE.md $F/AI_DISCLOSURE_A1.md && git commit -m "A1: add AI use disclosure"
git push origin main
echo "Pushed. Tag the final version only when ALL your tasks are in:  git tag -a submission -m 'Final submission - AI101 ML Assignment' && git push origin submission"

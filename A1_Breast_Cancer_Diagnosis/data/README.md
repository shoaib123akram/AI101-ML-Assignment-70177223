# Data — Task A1 (Breast Cancer Wisconsin, Diagnostic)

The dataset is **not** committed to GitHub. The notebook loads it offline from scikit-learn:

```python
from sklearn.datasets import load_breast_cancer
bc = load_breast_cancer(as_frame=True)
```

Alternative (UCI, id 17):

```python
from ucimlrepo import fetch_ucirepo   # pip install ucimlrepo
bc = fetch_ucirepo(id=17)
```

- 569 samples x 30 numeric features; 212 malignant, 357 benign; no missing values.
- scikit-learn codes malignant = 0, benign = 1; the notebook flips this so that malignant = 1 (positive class).
- Citation: W. H. Wolberg, W. N. Street, O. L. Mangasarian, "Breast Cancer Wisconsin (Diagnostic)", UCI Machine Learning Repository, 1995, doi:10.24432/C5DW2B (CC BY 4.0).

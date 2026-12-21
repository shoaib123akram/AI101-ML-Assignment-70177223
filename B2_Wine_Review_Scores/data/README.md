# Wine Reviews

Source: Wine Enthusiast reviews distributed by zynicide on [Kaggle](https://www.kaggle.com/datasets/zynicide/wine-reviews). The dataset card lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Derived data tables are shared under the same terms. Changes include filtering, normalization, feature extraction, aggregation and predictions. No full reviews are redistributed.

Use only `winemag-data-130k-v2.csv`. The default notebook loader calls KaggleHub and stores the dataset in its external cache. Alternatively download the archive from Kaggle outside this folder. Set the WINE_DATA environment variable to the ZIP or CSV path before opening Jupyter. For example in PowerShell,

```powershell
$env:WINE_DATA = "C:\Data\winemag-data-130k-v2.csv"
```

The executed notebook used a ZIP from the public Kaggle API. SHA-256 of its CSV is `52af2643c8ac29f010f0cc629dfbdda1c74aa0f332d11762af9ef3de4e567ac9`.

Ignore the exported CSV index. Remove exact duplicate review records, then retain the first of each normalized description. See [cleaning audit](../results/cleaning.csv) and [missingness](../results/dataset_statistics.csv). Do not upload raw reviews or credentials.

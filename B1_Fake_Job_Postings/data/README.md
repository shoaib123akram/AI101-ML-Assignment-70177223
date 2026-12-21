# EMSCAD | Real / Fake Job Posting Prediction

Shivam Bansal, [Kaggle dataset](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction). The Kaggle release lists CC0 Public Domain. The original source is the Employment Scam Aegean Dataset (EMSCAD).

The notebook uses KaggleHub to download the dataset into its external cache. Alternatively, download the ZIP from Kaggle and store it outside the assignment folder. Set JOB_DATA to the ZIP or extracted fake_job_postings.csv before launching Jupyter. For example in PowerShell,

```powershell
$env:JOB_DATA = "C:\Data\fake_job_postings.csv"
```

This run used the public Kaggle API archive. Its CSV SHA-256 is `59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60`. Do not include ads, API keys or credentials in your upload.

The source has 17,880 records and 18 columns including job_id and fraudulent. The ID and label are excluded from predictive inputs. Flags preserve missingness. Normalized identical model inputs are deduplicated before splitting. The [audit](../results/dataset_statistics.csv) and [split counts](../results/splits.csv) document the result.

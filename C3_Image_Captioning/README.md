# Experimental C3 — Flickr8k Image Captioning (`D:\AI101-C3-Testing`)

An isolated, resource-conscious experimental implementation of image captioning on the Flickr8k dataset, kept strictly separate from the main assignment repository (`D:\AI101-ML-Assignment`) and without any Git initialization or GitHub remotes.

---

## 1. Project Overview

This project builds and evaluates an end-to-end image captioning pipeline that takes raw RGB photographs and generates descriptive English captions. It contrasts a deterministic **Visual-Histogram Nearest-Neighbor Retrieval Baseline** (`48`-dim RGB color histograms) against pretrained **`Salesforce/blip-image-captioning-base`** (`224.0M` parameters; ViT-B/16 visual encoder + BERT causal cross-attention text decoder), alongside a Colab-ready GPU fine-tuning workflow.

---

## 2. Workspace Layout

- `notebooks/Flickr8k_Image_Captioning.ipynb` — Complete 24-section executed notebook.
- `data/flickr8k_subset.csv` & `data/images/` — Local 500-image / 2,500-caption subset (`300` train / `100` val / `100` test).
- `figures/` — Seven 300 DPI EDA, evaluation, and qualitative showcase PNGs.
- `models/blip-image-captioning-base/` & `models/nltk_data/` — Locally cached BLIP-base weights (`989.8 MB`) and NLTK WordNet data.
- `reports/` — Reserved directory for optional future experiment writeups.
- `requirements.txt` — Python dependency specification.

---

## 3. Dataset Source & Sampling

- **Source:** Hugging Face `jxie/flickr8k` (<https://huggingface.co/datasets/jxie/flickr8k>), preserving standard Karpathy `6,000` train / `1,000` validation / `1,000` test image splits.
- **Original Citation:** M. Hodosh, P. Young, and J. Hockenmaier, *"Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics,"* *JAIR*, vol. 47, pp. 853–899, 2013.
- **Experimental Subset:** `500` unique images (`2,500` captions, `5` per image):
  - `train`: `300` images (`1,500` captions)
  - `validation`: `100` images (`500` captions)
  - `test`: `100` images (`500` captions)
- **Leakage Prevention:** All 5 captions for each `image_id` remain strictly inside one split (`0` cross-split image overlaps, `0` missing/corrupt images).

---

## 4. Setup & Environment Instructions

1. Reuse the existing Python 3.11 environment (`D:\AI101-ML-Assignment\.venv`) or create an isolated virtual environment and install `D:\AI101-C3-Testing\requirements.txt`:
   ```powershell
   pip install -r D:\AI101-C3-Testing\requirements.txt
   ```
2. Verify NLTK WordNet availability (cached locally in `D:\AI101-C3-Testing\models\nltk_data` for METEOR scoring).
3. Ensure `D:\AI101-C3-Testing\data\flickr8k_subset.csv` and `D:\AI101-C3-Testing\models\blip-image-captioning-base\` are present for offline local execution.

---

## 5. Notebook Execution & Colab GPU Instructions

### Local CPU Execution
```powershell
cd D:\AI101-C3-Testing\notebooks
D:\AI101-ML-Assignment\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1200 --inplace Flickr8k_Image_Captioning.ipynb
```

### Google Colab GPU Fine-Tuning
- On CPU-only local hardware (`8 GB RAM`, `HAS_GPU = False`), Section 17 (`Fine-Tuning`) is automatically skipped to prevent out-of-memory errors and hours-long CPU training.
- To run fine-tuning (`2` epochs, mixed precision `fp16`, `batch_size=4`, `grad_accum=4`, `lr=1e-5`), upload `notebooks/Flickr8k_Image_Captioning.ipynb` and `data/` to Google Colab, select `Runtime -> Change runtime type -> T4 GPU`, and execute all cells (`HAS_GPU = True`).

---

## 6. Evaluation Methodology & Actual Results (`n = 100` Test Images, 5 Refs/Image)

Captions were evaluated using corpus **BLEU-1..4** (Chen–Cherry smoothing `method1`), max-over-5-reference **ROUGE-L** (`rouge_score`), **METEOR** (`nltk` + WordNet), and **CIDEr** (TF-IDF weighted 1–4-gram consensus with Gaussian length penalty):

| Model (Executed Locally on CPU) | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | METEOR | CIDEr | Mean Words | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Visual-NN Retrieval Baseline | 32.97 | 14.70 | 6.40 | 2.84 | 24.76 | 18.32 | 0.06 | 11.07 | 2.63 s |
| **BLIP-Base (Pretrained)** | **73.73** | **55.25** | **38.90** | **24.10** | **54.12** | **50.41** | **0.82** | **8.81** | **351.37 s** |

---

## 7. Limitations

1. **No Local Fine-Tuning:** Local evaluation reflects zero-shot pretrained `Salesforce/blip-image-captioning-base` inference only; fine-tuning requires Colab GPU.
2. **Experimental Subset Size:** Evaluated on `100` held-out test images (`500` total subset images) rather than all `1,000` test / `8,000` full Flickr8k images.
3. **Brevity vs. Fine-Grained Detail:** Pretrained BLIP-base averages `8.81` words per caption vs. `12.01` in test references, sometimes omitting secondary attire or interaction details.
4. **N-Gram Metric Sensitivity:** Valid generic paraphrases score lower under lexical metrics (`BLEU`/`ROUGE-L`) when reference captions use specific descriptors.

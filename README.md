# AI-101: Machine Learning Assignment — Three Data Modalities

## Student Information

| Field | Details |
|---|---|
| Student Name | Shoaib Akram |
| Roll Number | 70177223 |
| Section | C |
| Course | Introduction to Artificial Intelligence (AI-101) — Fall 2026 |
| Instructor | Dr. Muhammad Awais |
| University | The University of Lahore |
| GitHub Repository | [AI101-ML-Assignment-70177223](https://github.com/shoaib123akram/AI101-ML-Assignment-70177223) |

---

## Attempted Tasks (All 9 Tasks Across 3 Pools)

| Pool | Task ID | Task Title | Report PDF |
|---|---|---|---|
| Pool A (Numerical) | A1 | Breast Cancer Diagnosis from Cell-Nucleus Measurements | [A1_Report.pdf](A1_Breast_Cancer_Diagnosis/report/A1_Report.pdf) |
| Pool A (Numerical) | A2 | Predicting Concrete Compressive Strength | [A2_report.pdf](A2_Concrete_Strength/report/A2_report.pdf) |
| Pool A (Numerical) | A3 | Dry Bean Variety Recognition from Shape Features | [A3_Report.pdf](A3_Dry_Bean_Classification/report/A3_Report.pdf) |
| Pool B (Mixed: Numerical + Text) | B1 | Detecting Fraudulent Job Postings | [B1_Report.pdf](B1_Fake_Job_Postings/report/B1_Report.pdf) |
| Pool B (Mixed: Numerical + Text) | B2 | Predicting Wine Critic Scores from Tasting Notes and Metadata | [B2_Report.pdf](B2_Wine_Review_Scores/report/B2_Report.pdf) |
| Pool B (Mixed: Numerical + Text) | B3 | Clothing Review Star Rating Prediction | [B3_report.pdf](B3_Clothing_Reviews_Project/reports/B3_report.pdf) |
| Pool C (Sequence-to-Sequence) | C1 | English-to-Urdu Neural Machine Translation | [C1_Report.pdf](C1_English_Urdu_Translation/report/C1_Report.pdf) |
| Pool C (Sequence-to-Sequence) | C2 | Abstractive Summarisation of BBC News Articles | [C2_Report.pdf](C2_BBC_News_Summarization/report/C2_Report.pdf) |
| Pool C (Sequence-to-Sequence) | C3 | Image Captioning with CNN Encoder and LSTM Decoder | [C3_Report.pdf](C3_Image_Captioning/report/C3_Report.pdf) |

---

## Repository Structure

```text
AI101-ML-Assignment-70177223/
│
├── README.md
│
├── A1_Breast_Cancer_Diagnosis/
├── A2_Concrete_Strength/
├── A3_Dry_Bean_Classification/
│
├── B1_Fake_Job_Postings/
├── B2_Wine_Review_Scores/
├── B3_Clothing_Reviews_Project/
│
├── C1_English_Urdu_Translation/
├── C2_BBC_News_Summarization/
└── C3_Image_Captioning/
```

Each assignment folder contains its own Jupyter notebook, dependency file and PDF report, along with available supporting code, dataset instructions, figures, experimental results and AI disclosure documentation.

---

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/shoaib123akram/AI101-ML-Assignment-70177223.git
cd AI101-ML-Assignment-70177223
```

### 2. Create and Activate the Python Environment

```bash
conda create -n ai-lab python=3.11 -y
conda activate ai-lab
```

If the ai-lab environment already exists, simply activate it.

### 3. Install Required Dependencies

Navigate to the assignment folder you want to execute. For example:

```bash
cd A1_Breast_Cancer_Diagnosis
python -m pip install -r A1_requirements.txt
python -m pip install jupyter nbconvert
```

Use the requirements file available inside the selected assignment folder.

### 4. Download the Dataset

Follow the dataset download and preprocessing instructions provided inside each assignment folder.

Keep raw datasets and large model checkpoints locally.

### 5. Run the Jupyter Notebook

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Alternatively, execute the selected notebook directly. For example:

```bash
jupyter nbconvert --to notebook --execute --inplace A1_notebook.ipynb
```

### 6. GPU Requirements

A compatible GPU is recommended for Pool C deep learning tasks, including neural machine translation, news summarisation and image captioning.

Google Colab or Kaggle Notebooks can also be used for GPU-based training.

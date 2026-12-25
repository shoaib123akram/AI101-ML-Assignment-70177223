# AI101-ML-Assignment-70177223

**AI-101 Introduction to Artificial Intelligence · Fall 2026**<br>
The University of Lahore · Department of Intelligent Systems<br>
Instructor Dr. Muhammad Awais

| Student Name | Roll Number | Section |
| --- | --- | --- |
| Shoaib Akram | 70177223 | C |

## Assignment Reports

| Task | Assignment | Role | PDF Report |
| --- | --- | --- | --- |
| A1 | Breast Cancer Diagnosis | Bonus | [A1 Report](A1_Breast_Cancer_Diagnosis/report/A1_Report.pdf) |
| A2 | Concrete Strength Prediction | **Graded** | [A2 Report](A2_Concrete_Strength/report/A2_report.pdf) |
| A3 | Dry Bean Variety Recognition | Bonus | [A3 Report](A3_Dry_Bean_Classification/report/A3_Report.pdf) |
| B1 | Detecting Fraudulent Job Postings | Bonus | [B1 Report](B1_Fake_Job_Postings/report/B1_Report.pdf) |
| B2 | Wine Review Score Prediction | Bonus | [B2 Report](B2_Wine_Review_Scores/report/B2_Report.pdf) |
| B3 | Clothing Reviews | **Graded** | [B3 Report](B3_Clothing_Reviews_Project/reports/B3_report.pdf) |
| C1 | English to Urdu Translation | Bonus | [C1 Report](C1_English_Urdu_Translation/report/C1_Report.pdf) |
| C2 | Abstractive Summarisation of BBC News Articles | Bonus | [C2 Report](C2_BBC_News_Summarization/report/C2_Report.pdf) |
| C3 | Image Captioning | **Graded** | [C3 Report](C3_Image_Captioning/report/C3_Report.pdf) |

## Repository Structure

```text
AI101-ML-Assignment-70177223/
├── A1_Breast_Cancer_Diagnosis/
├── A2_Concrete_Strength/
├── A3_Dry_Bean_Classification/
├── B1_Fake_Job_Postings/
├── B2_Wine_Review_Scores/
├── B3_Clothing_Reviews_Project/
├── C1_English_Urdu_Translation/
├── C2_BBC_News_Summarization/
├── C3_Image_Captioning/
└── README.md
```

## How to Run

1. Clone the repository and enter the task folder. This example uses A2.

   ```bash
   git clone https://github.com/shoaib123akram/AI101-ML-Assignment-70177223.git
   cd AI101-ML-Assignment-70177223/A2_Concrete_Strength
   ```

2. Activate a Python virtual environment and install the task dependencies. A2 and B3 use `requirements.txt.txt`. A1, A3, B1 and B2 use the task ID followed by `_requirements.txt`. The C tasks use `requirements.txt`.

   ```bash
   python -m pip install -r requirements.txt.txt
   python -m pip install jupyterlab
   python -m jupyter lab
   ```

3. Open the task notebook. For B3 and C3, look inside `notebooks/`. Follow the task's dataset setup instructions, select the environment's Python kernel and run the cells in order.

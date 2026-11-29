# AI-101 Machine Learning Assignment

## Task B3: Predicting Star Ratings of E-Commerce Clothing Reviews

### Project Overview
This project focuses on predicting customer star ratings using the Women's E-Commerce Clothing Reviews dataset.

Machine learning models are trained using review text, numerical features, and categorical product information.

### Dataset
Dataset Name: Women's E-Commerce Clothing Reviews

Dataset Source: Kaggle

Dataset Link:
https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

Target Variable: Rating (1–5 stars)

### Models Used
- Logistic Regression
- Linear Support Vector Machine (Linear SVM)
- Random Forest

Class-weighted model versions are also compared.

### Project Structure

```text
B3_Clothing_Reviews_Project/
│
├── data/
├── notebooks/
├── figures/
├── results/
├── reports/
│
├── README.md
├── requirements.txt
└── AI_DISCLOSURE.md
```

### Installation

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

### Running the Project

1. Download the dataset from Kaggle.
2. Read the instructions in the `data/README.md` file.
3. Open the notebook in the `notebooks/` folder.
4. Run all notebook cells from beginning to end.
5. Check the generated figures and results.

### Evaluation
The models are evaluated using:
- Accuracy
- Macro-F1
- Weighted-F1
- Per-class Recall
- Ordinal Mean Absolute Error
- Confusion Matrix

### Reproducibility
A fixed random seed is used for reproducibility. Data preprocessing is fitted using training data to prevent data leakage.

### AI Use
Details of AI assistance are provided in `AI_DISCLOSURE.md`.
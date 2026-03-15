# Mercedes-Benz Greener Manufacturing – Machine Learning Project

## Project Overview

This project aims to reduce the time a Mercedes-Benz vehicle spends on the testing bench by predicting testing time based on different feature configurations. By building a machine learning model, we can estimate the testing duration and help optimize the manufacturing process.

The dataset represents different permutations of car features, and the goal is to predict the **test bench time (`y`)** for each configuration.

This project demonstrates a complete machine learning pipeline including **data preprocessing, feature engineering, dimensionality reduction, and model training using XGBoost**.

---

## Problem Statement

Mercedes-Benz engineers use a testing system to ensure safety and reliability for each car configuration. However, the process can be time-consuming due to the large number of feature combinations.

Using machine learning, we aim to:

* Predict the time required for testing a vehicle
* Improve testing efficiency
* Reduce production delays
* Contribute to lower carbon dioxide emissions

---

## Project Workflow

The machine learning pipeline used in this project includes the following steps:

1. Data loading
2. Data preprocessing
3. Handling categorical variables with Label Encoding
4. Removing zero-variance features
5. Dimensionality reduction using PCA
6. Train-validation split
7. Model training using XGBoost
8. Model evaluation using R² score
9. Prediction on test dataset
10. Exporting predictions to a CSV file

---

## Dataset

The dataset consists of:

* **train.csv** – Training dataset including the target variable `y`
* **test.csv** – Test dataset used for predictions

Features represent different vehicle configuration options.

Target variable:

* **y** → Time a car spends on the test bench

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost

---

## Project Structure

```
MercedesBenz-Project
│
├── train.csv
├── test.csv
├── Mercedes_Benz-Greener-Manufacturing.py
├── submission.csv
└── README.md
```

---

## Installation

Clone the repository:

```
git clone https://github.com/yourusername/MercedesBenz-Project.git
cd MercedesBenz-Project
```

Install required libraries:

```
pip install pandas numpy scikit-learn xgboost
```

---

## Model

The model used in this project is **XGBoost Regressor**, a powerful gradient boosting algorithm that performs well on structured/tabular datasets.

Dimensionality reduction is performed using **Principal Component Analysis (PCA)** to reduce feature complexity and improve model performance.

---

## Evaluation Metric

The model is evaluated using the **R² Score**, which measures how well the model explains the variance in the target variable.

---

## Output

The final predictions are stored in:

```
submission.csv
```

Format:

```
ID,y
1,85.23
2,91.76
3,76.15
```

---

## Author

Furkan Dogan
Machine Learning & AI Enthusiast

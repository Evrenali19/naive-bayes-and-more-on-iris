# Naive Bayes and More on Iris 🌸

This project focuses on applying **Naive Bayes Classification** on the popular **Iris dataset**, while also comparing its performance with several other well-known classification algorithms using scikit-learn.

## 📌 Project Overview

- I initially applied **Naive Bayes classification**, aiming to understand and implement the core logic of the algorithm.
- Then I extended the project by evaluating **other classifiers** that I had previously learned, including:
  - Logistic Regression (with One-vs-One and One-vs-Rest strategies)
  - Support Vector Classification (SVC) with both linear and RBF kernels
- I used **GridSearchCV** to perform **hyperparameter tuning** for each model and compare their classification performance.

## 📊 Dataset

- Dataset: [Iris Species Dataset](https://www.kaggle.com/datasets/uciml/iris)  
- Source: Kaggle (originally from UCI Machine Learning Repository)  
- It is a very **popular and widely used dataset** for testing classification algorithms.  
- The dataset contains **150 samples** of iris flowers from three different species, with **4 numerical features**:  
  `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, and `PetalWidthCm`.

## 🧪 Methods Applied

### 1. Exploratory Data Analysis (EDA)
- Visualized feature distributions and relationships using **Seaborn scatter plots**.
- Confirmed that some classes (e.g., Setosa) are linearly separable based on petal features.

### 2. Feature Engineering
- Performed **feature scaling** using `StandardScaler`, since algorithms like SVC and Logistic Regression are sensitive to feature magnitude.

### 3. Model Training and Evaluation
Each classifier was:
- Trained on the **scaled data** (`X_train_scaled`)
- Tuned using **GridSearchCV** with **Stratified K-Fold Cross-Validation**
- Evaluated on the **test set** using:
  - Accuracy Score
  - Confusion Matrix
  - Precision, Recall, F1-Score (via `classification_report`)

All classifiers achieved **perfect accuracy (1.00)** on the test set — confirming the linearly separable nature of the dataset.

## 🧠 Models Used

| Classifier                  | Accuracy | Notes |
|----------------------------|----------|-------|
| Naive Bayes (Gaussian)     | 1.00     | Simple, fast, performed perfectly |
| Logistic Regression (OvO)  | 1.00     | Used OneVsOneClassifier wrapper |
| Logistic Regression (OvR)  | 1.00     | Used OneVsRestClassifier wrapper |
| SVC (Linear Kernel)        | 1.00     | Tuned with various C values |
| SVC (RBF Kernel)           | 1.00     | Tuned with C and gamma |

## 📁 Project Structure
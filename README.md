# KNN From Scratch - Diabetes Predictor

This project is a machine learning classification model built using a custom implementation of the K-Nearest Neighbors (KNN) algorithm in Python. The model predicts whether a patient is likely to have diabetes based on medical measurements.

## What is KNN?

K-Nearest Neighbors (KNN) is a supervised machine learning algorithm used for classification and regression tasks.

For classification:
1. The algorithm calculates the distance between a new data point and all training data points.
2. It selects the K closest neighbors.
3. The majority class among those neighbors becomes the prediction.

This project uses Euclidean distance to measure similarity between data points.

---

## Dataset

This project uses the Pima Indians Diabetes Dataset.

Features include:
- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

Target:
- `0` = No diabetes
- `1` = Diabetes

Dataset source:
https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

---

## How Accuracy Was Measured

The dataset was split into:
- 80% training data
- 20% testing data

After training the KNN model, predictions were made on the testing set.

Accuracy was calculated using:

```python
accuracy = np.sum(predictions == y_test) / len(y_test)
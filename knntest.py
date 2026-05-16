from knn import KNN
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import numpy as np
import pandas as pd

dataset = pd.read_csv("diabetes.csv")

X = dataset.drop(columns=['Outcome'])
y = dataset['Outcome']

X = X.values
y = y.values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1234
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

clf = KNN(k=3)
clf.fit(X_train, y_train)

predictions = clf.predict(X_test)

print(confusion_matrix(y_test, predictions))

acc = np.sum(predictions == y_test) / len(y_test)
print(acc)


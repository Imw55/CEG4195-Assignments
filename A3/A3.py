from datasets import load_dataset
import pandas as pd
import sklearn as sk
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, RocCurveDisplay, roc_curve, precision_score, mean_squared_error, recall_score, f1_score, PrecisionRecallDisplay, precision_recall_curve
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

# Load training dataset
ds_train = load_dataset("stanfordnlp/imdb", split="train", token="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")
df_train = ds_train.to_pandas()

# Load test dataset
ds_test = load_dataset("stanfordnlp/imdb", split="test", token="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")
df_test = ds_test.to_pandas()

# From EDA, no missing value preprocessing required

# Fit text field to vector
vectorizer = TfidfVectorizer()
ds_test_vect = vectorizer.fit_transform(ds_train['text'])

# Fit model on logistic regression
md = LogisticRegression()
md.fit(ds_test_vect, ds_train['label'])

'''
sample = ["is not good"]
sample_vect = vectorizer.transform(sample)
print(md.predict(sample_vect))
'''

# Transform test data for prediction
X_test = vectorizer.transform(ds_test['text'])
y_test = ds_test['label']
y_pred = md.predict(X_test)

# Take accuracy by mean difference of predicted value and test-set laels
accuracy = (y_pred == y_test).mean()
print("Accuracy:" + str(accuracy))

#Take F1 Score
print("F1 Score:"  + str(f1_score(y_test,y_pred, average="macro")))

#Take Recall Score
print("Recall Score: " + str(recall_score(y_test, y_pred, average='macro')))

#Take MSE
print("MSE: " + str(mean_squared_error(y_test, y_pred)))

#Take Precision
print("Precision: " + str(precision_score(y_test, y_pred)))

#Show Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
cm_display = ConfusionMatrixDisplay(cm).plot()
plt.show()

#Show ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred, pos_label=md.classes_[1])
roc_display = RocCurveDisplay(fpr=fpr, tpr=tpr).plot()
plt.show()

#Show PRC
prec, recall, _ = precision_recall_curve(y_test, y_pred, pos_label=md.classes_[1])
pr_display = PrecisionRecallDisplay(precision=prec, recall=recall).plot()
plt.show()















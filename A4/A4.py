from datasets import load_dataset
import sklearn as sk
import pandas as pd
import numpy as np
import seaborn as sn
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Load training dataset
ds_train = load_dataset("ag_news", split="train", token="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")
df_train = ds_train.to_pandas()

# Load test dataset
ds_test = load_dataset("ag_news", split="test", token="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")
df_test = ds_test.to_pandas()

# Vectorize training text
vectorizer = TfidfVectorizer()
x_train = vectorizer.fit_transform(ds_train['text'])

# Elbow Calculation
inertia = []
k_values = range(2, 11)

for k in k_values:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(x_train)
    inertia.append(km.inertia_)

plt.plot(k_values, inertia, marker='o')
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal k")
plt.show()

# Get 2D Visualization
svd = TruncatedSVD(n_components=2, random_state=42)
X_2d = svd.fit_transform(x_train)

# Fit Clustering Model
md = KMeans(n_clusters=4)
md.fit(x_train)

# Cluster labels from KMeans
labels = md.labels_

# Plot
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels)
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.title("KMeans Clusters")
plt.show()

df_train["cluster"] = labels
print(pd.crosstab(df_train["label"], df_train["cluster"]))

x = x_train
y = labels

X_tr, X_val, y_tr, y_val = train_test_split(
    x, y, test_size=0.2, random_state=42
)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_tr, y_tr)

y_val_pred = clf.predict(X_val)

print(classification_report(y_val, y_val_pred))
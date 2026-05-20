from lazypredict.Supervised import LazyClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import pandas as pd

set = load_iris()
x = pd.DataFrame(set.data, columns=set.feature_names)
y = set.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

clf = LazyClassifier(verbose=1, ignore_warnings=True, custom_metric=None)

models, predictions = clf.fit(x_train, x_test, y_train, y_test)
print(models)
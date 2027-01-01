from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

X, y = fetch_openml('mnist_784', version=1, return_X_y=True)

y = y.astype(int)
X = ((X / 255.0) - 0.5) * 2
X_train, X_test, y_train, y_test = \
    train_test_split(X, y, test_size=10000,
                     random_state=123, stratify=y)













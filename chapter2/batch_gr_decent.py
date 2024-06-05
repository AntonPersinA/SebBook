import numpy as np

class AdalineCG(object):
    def __init__(self, eta=0.01, n_iter=50, random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y):
        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=1 + X.shape[1])
        self.cost_ = []

        for i in range(self.n_iter):
            net_input = self.net_input(X)
            output = self.activation(net_input)
            errors = (y - output)
            self.w_[1:] += self.eta * X.T.dot(errors)
            self.w_[0] += self.eta * errors.sum()
            cost = (errors**2).sum() / 2.0
            self.cost_.append(cost)
        return self

    def net_input(self, X):
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def activation(self, X):
        return X

    def predict(self, X):
        return np.where(self.activation(self.net_input(X)) >= 0, 1, -1)

ada1 = AdalineCG(n_iter=10, eta=0.01)

import os
import pandas as pd

df = pd.read_csv("https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data", header=None, encoding="utf-8")
df.tail()

import matplotlib.pyplot as plt

def show_IData_res(X, y):
    plt.scatter(X[:50, 0], X[:50, 1], color='red', marker='o', label='щетенистый')
    plt.scatter(X[50:100, 0], X[50:100, 1], color='blue', marker='x', label='разноцветный')

    plt.xlabel('Длина чашелистика [см]')
    plt.ylabel('Длина лепестка [см]')
    plt.legend(loc='upper left')

    plt.show()


def init_dataset(df, show=False):
    y = df.iloc[0: 100, 4].values
    y = np.where(y == 'Iris-setosa', -1, 1)

    X = df.iloc[0:100, [0, 2]].values
    if show is True:
        show_IData_res(X, y)

    return X, y

X, y = init_dataset(df, False)

fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))
ada1 = AdalineCG(n_iter=10, eta=0.01).fit(X, y)

ax[0].plot(range(1, len(ada1.cost_) + 1),
           np.log10(ada1.cost_), marker='o')
ax[0].set_xlabel("Epoch")
ax[0].set_ylabel("Log SSE")
ax[0].set_title("Adaline - скорость обучения 0.01")

ada1 = AdalineCG(n_iter=10, eta=0.0001).fit(X, y)

ax[1].plot(range(1, len(ada1.cost_) + 1),
           np.log10(ada1.cost_), marker='o')
ax[1].set_xlabel("Epoch")
ax[1].set_ylabel("Log SSE")
ax[1].set_title("Adaline - скорость обучения 0.0001")
plt.show()
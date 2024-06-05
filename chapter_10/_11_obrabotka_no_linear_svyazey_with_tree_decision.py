import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor

df = pd.read_csv("housing.data.txt",
                 header=None,
                 sep='\s+')

df.columns = ['CRIM', 'ZN', 'INDUS', 'CHAS',
              'NOX', 'RM', 'AGE', 'DIS', 'RAD',
              'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']


X = df[['LSTAT']].values
y = df['MEDV'].values

max_depth = 3
tree = DecisionTreeRegressor(max_depth=max_depth)
tree.fit(X, y)

sort_idx = X.flatten().argsort()

from sklearn.metrics import mean_squared_error, r2_score
def lin_regplot(X, y, model):
    global max_depth
    y_lin_pred = tree.predict(X)
    plt.scatter(X, y,  label='Tree %d' % (max_depth),
                c='steelblue', edgecolor='white', s=70)
    plt.plot(X, model.predict(X), color='black', lw=2,
             label='MSE: %.3f   r2: %.3f' %
                   (mean_squared_error(y, y_lin_pred), r2_score(y, y_lin_pred)))
    return

lin_regplot(X[sort_idx], y[sort_idx], tree)
plt.xlabel('% lower status of the population [LSTAT]')
plt.ylabel('Price in $1000s [MEDV]')
#plt.savefig('images/10_14.png', dpi=300)
plt.legend(loc='upper right')
plt.show()

y_lin_pred = tree.predict(X)
print('Training MSE tree: %.3f' % (
        mean_squared_error(y, y_lin_pred)))

print('Training r2 tree: %.3f' % (
        r2_score(y, y_lin_pred)))



















import numpy as np
import pandas as pd
df = pd.read_csv("housing.data.txt",
                 header=None,
                 sep='\s+')

df.columns = ['CRIM', 'ZN', 'INDUS', 'CHAS',
              'NOX', 'RM', 'AGE', 'DIS', 'RAD',
              'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']

X = df[['RM']].values
y = df['MEDV'].values
print(X.shape)

from sklearn.linear_model import RANSACRegressor
from sklearn.linear_model import LinearRegression

ransac = RANSACRegressor(LinearRegression(),
                         max_trials=100,
                         min_samples=50,
                         loss="absolute_error",
                         residual_threshold=5.0,
                         random_state=0)
ransac.fit(X, y)

from matplotlib import pyplot as plt
inlier_mask = ransac.inlier_mask_
outlier_mask = np.logical_not(inlier_mask)

line_X = np.arange(3, 10, 1)
line_y_ransac = ransac.predict(line_X[:, np.newaxis])
plt.scatter(X[inlier_mask], y[inlier_mask],
            c="steelblue", edgecolors="white",
            marker="o", label="inlier threshold")
plt.scatter(X[outlier_mask], y[outlier_mask],
            c="limegreen", edgecolors="white",
            marker="s", label="выбросы")
plt.plot(line_X, line_y_ransac, label="black", lw=2)
plt.xlabel('Cpeднee количество комнат [RМ ]')
plt.ylabel('Цена в тыс. долларов [MEDV]')
plt.legend(loc='upper left')

#plt.savefig('images/10_08.png', dpi=300)
plt.show()




print('Slope: %.3f' % ransac.estimator_.coef_[0])
print('Intercept: %.3f' % ransac.estimator_.intercept_)










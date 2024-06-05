
import pandas as pd
df = pd.read_csv("housing.data.txt",
                 header=None,
                 sep='\s+')

df.columns = ['CRIM', 'ZN', 'INDUS', 'CHAS',
              'NOX', 'RM', 'AGE', 'DIS', 'RAD',
              'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']

X = df[['RM']].values
y = df['MEDV'].values

from sklearn.linear_model import LinearRegression
slr = LinearRegression()
slr.fit(X, y)
y_pred = slr.predict(X)
print("_: %.3f" % slr.coef_[0])
print("|``|: %.3f" % slr.intercept_)


from matplotlib import pyplot as plt
def lin_regplot(X, y, model):
    plt.scatter(X, y, c='steelblue', edgecolor='white')
    plt.plot(X, model.predict(X), color='black', lw=2)
    return



lin_regplot(X, y, slr)
plt.xlabel('Average number of rooms [RM] ()')
plt.ylabel('Price in $1000s [MEDV] ()')
plt.show()





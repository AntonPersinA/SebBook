import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

df = pd.DataFrame([
    ['green', 'M', 10.1, 'class2'],
    ['red', 'L', 13.5, 'class1'],
    ['blue', 'XL', 15.3, 'class2']])

df.columns = ['color', 'size', 'price', 'classlabel']
print(df, '\n')

size_maping = {
    'XL': 3,
    "L": 2,
    'M': 1
}

df['size'] = df['size'].map(size_maping)
print(df, '\n')

inv_size_maping = {v: k for k,v in size_maping.items()}

# df['size'] = df['size'].map(inv_size_maping)
# print(df, '\n')

class_maping = {label: idx for idx, label in enumerate(np.unique(df["classlabel"]), start=0)}
print(class_maping, '\n')

df['classlabel'] = df["classlabel"].map(class_maping)
print(df, '\n')

# inv_class_maping = {v: k for k, v in class_maping.items()}
# df['classlabel'] = df["classlabel"].map(inv_class_maping)
# print(df,'\n')

class_le = LabelEncoder()
# y = class_le.fit_transform(df['classlabel'].values)
# print(y, '\n')

# y = class_le.inverse_transform(y)
# print(y, '\n')


X = df[['color', 'size', 'price']].values
color_le = LabelEncoder()
X[:, 0] = color_le.fit_transform(X[:, 0])
print(X, '\n|')

X = df[['color', 'size', 'price']].values
print(X, '\n')
color_ohe = OneHotEncoder()
X = color_ohe.fit_transform(X[:, 0].reshape(-1, 1)).toarray()
print(X, '\n')

X = df[['color', 'size', 'price']].values
c_transf = ColumnTransformer([
    ("onehot", OneHotEncoder(), [0]),
    ('nothing', 'passthrough', [1, 2])
])
X = c_transf.fit_transform(X).astype(float)
print(X, '\n')

print(pd.get_dummies(df[['color', 'size', 'price']], drop_first=True), '\n')


X = df[['color', 'size', 'price']].values
color_ohe = OneHotEncoder(categories='auto', drop="first")
X = color_ohe.fit_transform(X[:, 0].reshape(-1, 1)).toarray()
print(X, '\n')


X = df[['color', 'size', 'price']].values
color_ohe = OneHotEncoder(categories='auto', drop="first")
c_transf = ColumnTransformer([
    ('oneshot', color_ohe, [0]),
    ('nothing', 'passthrough', [1,2])
])
X = c_transf.fit_transform(X).astype(float)
print(X, '\n')

df = pd.DataFrame([['green', 'M', 10.1, 'class2'],
                   ['red', 'L', 13.5, 'class1'],
                   ['blue', 'Xl', 15.3, 'class2']])
df.columns = ['color', 'size', 'price', 'classlabel']
print(df, '\n')

df["x > M"] = df['size'].apply(lambda x:
                               1 if x in {'L', "Xl"} else 0)
df["x > L"] = df['size'].apply(lambda x:
                               1 if x in {"Xl"} else 0)

del df['size']
print(df)







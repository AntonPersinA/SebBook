import pandas as pd
from io import StringIO
import numpy as np
from sklearn.impute import SimpleImputer

csv_data = \
'''
A,B,C,D
1.0,2.0,3.0,4.0
5.0,6.0,,
10.0,11.0,12.0,
13.0,,3.0,1.0
'''


df = pd.read_csv(StringIO(csv_data))
print(df)

imr = SimpleImputer(missing_values=np.nan, strategy='mean')
imr.fit(df.values)

imputed_data = imr.transform(df.values)
print("\n", imputed_data)

# imr = SimpleImputer(missing_values=np.nan, strategy='median')
# imr.fit(df.values)
#
# imputed_data = imr.transform(df.values)
# print("\n", imputed_data)
print("\n", df.fillna(df.mean()))

df_ = df.isnull().sum()
# print(df_)

# print(df.values)

d = df.dropna(axis=0, how="all", subset=['D', 'C'])
# print(d)
d = df.dropna(axis=1)
# print(d)





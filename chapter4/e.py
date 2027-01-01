import pandas as pd
from io import StringIO
import numpy as np
from sklearn.impute import SimpleImputer


csv_data= \
'''
A,B,C,D
,,,4.0
,6.0,,8.0
10.0,11.0,12.0,
20,25,30,-10
10,20,30,40
'''
# imr=SimpleImputer(missing_values=np.nan,strategy='mean')
df=pd.read_csv(StringIO(csv_data))
print(df.values)
# imr.fit(df.values)
# imputed_data=imr.transform(df.values)
print(df)
# print(imputed_data)


# print(df.isnull().sum())
# df1=df.dropna(axis=0,thresh=1)
# df2=df.dropna(axis=0,subset=['B','D'])
# print()
# print(df2)
# print()
# print(df2)

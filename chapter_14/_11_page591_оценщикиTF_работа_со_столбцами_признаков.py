import numpy as np
import pandas as pd
import tensorflow as tf

tf.random.set_seed(1)
np.random.seed(1)

dataset_path = tf.keras.utils.get_file(
    "auto-mpg.data",
    ("http://archive.ics.uci.edu/ml/machine-learning-databases"
     "/auto-mpg/auto-mpg.data")
)

column_names = [
    'MPG', 'Cylinders', 'Displacement', 'Horsepower',
    'Weight', 'Acceleration', 'ModelYear', 'Origin'
]
df = pd.read_csv(dataset_path,
                 names=column_names,
                 na_values='?',
                 comment='\t',
                 sep=" ",
                 skipinitialspace=True)
df = df.dropna()
df = df.reset_index(drop=True)

import sklearn
import sklearn.model_selection

df_train, df_test = \
    sklearn.model_selection.train_test_split(df, train_size=0.8)
train_stats = df_train.describe().transpose()
# print(train_stats)

numeric_column_names = [
    'Cylinders', 'Displacement', 'Horsepower',
    'Weight', 'Acceleration'
]


df_train_norm, df_test_norm = df_train.copy(), df_test.copy()

for col_name in numeric_column_names:
    mean = train_stats.loc[col_name, 'mean']
    std = train_stats.loc[col_name, 'std']
    df_train_norm.loc[:, col_name] = (
        ((df_train_norm.loc[:, col_name].astype(float) - mean) / std).astype(float)
    )
    df_test_norm.loc[:, col_name] = (
            ((df_test_norm.loc[:, col_name].astype(float) - mean) / std).astype(float)
    )

# print(df_train_norm.tail())



numeric_features = []
for col_name in numeric_column_names:
    numeric_features.append(
        tf.feature_column.numeric_column(key=col_name)
    )

# import pprint
# pprint.pprint(numeric_features)


feature_year = tf.feature_column.numeric_column(key="ModelYear")

bucketized_features = []

bucketized_features.append(tf.feature_column.bucketized_column(
    source_column=feature_year,
    boundaries=[73, 76, 79]))


print(bucketized_features)


feature_origin = \
    tf.feature_column.categorical_column_with_vocabulary_list(
        key="Origin",
        vocabulary_list=[1,2,3]
    )



categorical_indicator_features = []
categorical_indicator_features.append(
    tf.feature_column.indicator_column(feature_origin)
)
















































import numpy as np
import tensorflow as tf
import pandas as pd
import sklearn
import sklearn.model_selection
#КОД НЕ РАБОТАЕТ, Я ХЗ ПОЧЕМУ    19.04.24(ДЕЛАЛ 1 РАЗ)

tf.random.set_seed(1)
np.random.seed(1)


dataset_path = tf.keras.utils.get_file("auto-mpg.data",
                                       ("http://archive.ics.uci.edu/ml/machine-learning-databases"
                                        "/auto-mpg/auto-mpg.data"))

column_names = ['MPG', 'Cylinders', 'Displacement', 'Horsepower',
                'Weight', 'Acceleration', 'ModelYear', 'Origin']

df = pd.read_csv(dataset_path, names=column_names,
                 na_values="?", comment='\t',
                 sep=" ", skipinitialspace=True)

df.tail()

print(df.isna().sum())

df = df.dropna()
df = df.reset_index(drop=True)
df.tail()

df_train, df_test = sklearn.model_selection.train_test_split(df, train_size=0.8)
train_stats = df_train.describe().transpose()

numeric_column_names = ['Cylinders', 'Displacement', 'Horsepower', 'Weight', 'Acceleration']

df_train_norm, df_test_norm = df_train.copy(), df_test.copy()

for col_name in numeric_column_names:
    mean = train_stats.loc[col_name, 'mean']
    std = train_stats.loc[col_name, 'std']
    df_train_norm.loc[:, col_name] = (df_train_norm.loc[:, col_name] - mean) / std
    df_test_norm.loc[:, col_name] = (df_test_norm.loc[:, col_name] - mean) / std

df_train_norm.tail()





BATCH_SIZE = 10
train_x, train_y = df_train.values[:, :], df_train.pop('MPG').values[:, np.newaxis]
test_x, test_y = df_test.values[:, :], df_test.pop('MPG').values[:, np.newaxis]
dataset_train = tf.data.Dataset.from_tensor_slices(
    (train_x, train_y)
).batch(BATCH_SIZE)
dataset_test = tf.data.Dataset.from_tensor_slices(
    (test_x, test_y)
).batch(BATCH_SIZE)



print(train_x.shape)
print(train_y.shape)




model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(units=32,
                                activation='relu'))
model.add(tf.keras.layers.Dense(units=8,
                                activation='relu'))
model.add(tf.keras.layers.Dense(units=1,
                                activation='sigmoid'))
model.build(input_shape=(None, 8))
model.summary()
model.compile(
    optimizer=tf.keras.optimizers.legacy.SGD(),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=['accuracy']
)


EPOCHS = 1000
total_steps = EPOCHS * int(np.ceil(len(df_train) / BATCH_SIZE))
print('Training Steps:', total_steps)

hist = model.fit(
    dataset_train,
    epochs=EPOCHS,
    validation_data=dataset_test
)

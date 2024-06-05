import tensorflow as tf
import numpy as np
#Здесь другим способом реализована модель из 7

x = np.random.uniform(low=-1, high=1, size=(200, 2))
y = np.ones(len(x))
y[x[:, 0] * x[:, 1] < 0] = 0


x_train = x[:100, :]
y_train = y[:100]

x_valid = x[100:, :]
y_valid = y[100:]

tf.random.set_seed(1)

inputs = tf.keras.Input(shape=(2,))

h1 = tf.keras.layers.Dense(units=4,
                           activation='relu')(inputs)
h2 = tf.keras.layers.Dense(units=4, activation='relu')(h1)
h3 = tf.keras.layers.Dense(units=4, activation='relu')(h2)

outputs = tf.keras.layers.Dense(units=1, activation='sigmoid')(h3)

model = tf.keras.Model(inputs=inputs, outputs=outputs)
model.summary()


model.compile(
    optimizer=tf.keras.optimizers.SGD(),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=['Accuracy']
)
hist = model.fit(
    x_train, y_train,
    validation_data=(x_valid, y_valid),
    epochs=30, batch_size=2, verbose=0
)

hist = hist.history

print("\nAccuracy test: %.3f" % hist['Accuracy'][-1])
print("Val accuracy test: %.3f" % hist['val_Accuracy'][-1])

print("\nLoss test: %.3f" % hist['loss'][-1])
print("Val loss test: %.3f" % hist['val_loss'][-1])




















































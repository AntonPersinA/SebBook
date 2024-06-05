import tensorflow as tf
import numpy as np

#Здесь другим способом реализована модель из 7 и из 8

tf.random.set_seed(1)
np.random.seed(1)

x = np.random.uniform(low=-1, high=1, size=(500, 2))
y = np.ones(len(x))
y[x[:, 0] * x[:, 1] < 0] = 0


x_train = x[:100, :]
y_train = y[:100]

x_valid = x[100:, :]
y_valid = y[100:]


class MyModel(tf.keras.Model):
    def __init__(self, input_shape=(None, 2)):
        super(MyModel, self).__init__()
        self.hidden_1 = tf.keras.layers.Dense(
            # input_shape=(None, 2),
            units=4, activation='relu',
            kernel_initializer=tf.keras.initializers.glorot_normal(),
            bias_initializer=tf.keras.initializers.glorot_normal()
        )
        self.hidden_2 = tf.keras.layers.Dense(
            units=4, activation='relu',
            kernel_initializer=tf.keras.initializers.glorot_normal(),
            bias_initializer=tf.keras.initializers.glorot_normal()
        )
        self.hidden_3 = tf.keras.layers.Dense(
            units=4, activation='relu',
            kernel_initializer=tf.keras.initializers.glorot_normal(),
            bias_initializer=tf.keras.initializers.glorot_normal()
        )
        self.output_layer = tf.keras.layers.Dense(
            units=1, activation='sigmoid',
            kernel_initializer=tf.keras.initializers.glorot_normal(),
            bias_initializer=tf.keras.initializers.glorot_normal()
        )

    def call(self, inputs):
        h = self.hidden_1(inputs)
        h = self.hidden_2(h)
        h = self.hidden_3(h)
        return self.output_layer(h)

model = MyModel()
model.build(input_shape=(None, 2))
model.summary()

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy'],
)


hist = model.fit(
    x=x_train, y=y_train,
    validation_data=(x_valid, y_valid),
    epochs=200, batch_size=2, verbose=1
)


hist = hist.history

print("\nAccuracy test: %.3f" % hist['accuracy'][-1])
print("Val accuracy test: %.3f" % hist['val_accuracy'][-1])

print("\nLoss test: %.3f" % hist['loss'][-1])
print("Val loss test: %.3f" % hist['val_loss'][-1])









































































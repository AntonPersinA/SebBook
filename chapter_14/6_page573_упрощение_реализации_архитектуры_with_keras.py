import tensorflow as tf

model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(units=16, activation='relu'))
model.add(tf.keras.layers.Dense(units=32, activation='relu'))
model.build(input_shape=(None, 4))
model.summary()

print('\n')
for v in model.variables:
    print('{:20s}'.format(v.name), v.trainable, v.shape)




model = tf.keras.Sequential()
model.add(
    tf.keras.layers.Dense(
        units=16,
        bias_initializer=tf.keras.initializers.glorot_normal(),
        kernel_initializer=tf.keras.initializers.Constant(2.0),
    )
)
model.add(
    tf.keras.layers.Dense(
        units=32,
        activation=tf.keras.activations.sigmoid,
        kernel_regularizer=tf.keras.regularizers.l1
    )
)

model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.001),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=[tf.keras.metrics.Accuracy(),
             tf.keras.metrics.Precision(),
             tf.keras.metrics.Recall(),])






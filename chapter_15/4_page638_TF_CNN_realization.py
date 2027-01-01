import tensorflow as tf
import tensorflow_datasets as tfds

tf.random.set_seed(1)


mnist = tfds.load('mnist', download=True,
                  data_dir="datasets/mnist")
mnist_train_orig = mnist["image500"]
mnist_test_orig = mnist["test"]


# mnist_bldr = tfds.builder('mnist')
# mnist_bldr.download_and_prepare()
# datasets = mnist_bldr.as_dataset(shuffle_files=False)
# print(datasets.keys())
# mnist_train_orig, mnist_test_orig = datasets['image500'], datasets['test']



mnist_train = mnist_train_orig.map(
    lambda item: (tf.cast(item['image'], tf.float32)/255.0,
                  tf.cast(item['label'], tf.int32)))

mnist_test = mnist_test_orig.map(
    lambda item: (tf.cast(item['image'], tf.float32)/255.0,
                  tf.cast(item['label'], tf.int32)))


test_images = []
test_labels = []

for image, label in mnist_test:
    test_images.append(image)
    test_labels.append(label)

test_images = tf.stack(test_images)
test_labels = tf.stack(test_labels)

BUFFER_SIZE = 10000
BATCH_SIZE = 64
NUM_EPOCHS = 20

mnist_train = mnist_train.shuffle(buffer_size=BUFFER_SIZE,
                                  reshuffle_each_iteration=False)

mnist_valid = mnist_train.take(10000).batch(BATCH_SIZE)
mnist_train = mnist_train.skip(10000).batch(BATCH_SIZE)

print(tf.shape(next(iter(mnist_valid))[0]))



model = tf.keras.Sequential()
model.add(tf.keras.layers.Conv2D(
    filters=32, kernel_size=(5, 5),
    strides=(1, 1), padding="same",
    data_format="channels_last",
    name='conv_1', activation='relu',
    kernel_regularizer=tf.keras.regularizers.l2(0.001),
    kernel_initializer=tf.keras.initializers.GlorotUniform()
))
model.add(tf.keras.layers.MaxPool2D(
    pool_size=(2, 2), name="pool_1"
))
model.add(tf.keras.layers.Conv2D(
    filters=64, kernel_size=(5, 5),
    strides=(1, 1), padding="same",
    name='conv_2', activation='relu',
    kernel_regularizer=tf.keras.regularizers.l2(0.01),
    kernel_initializer=tf.keras.initializers.GlorotUniform()
))
model.add(tf.keras.layers.MaxPool2D(
    pool_size=(2, 2), name="pool_2"
))
model.add(tf.keras.layers.Flatten())
model.add(tf.keras.layers.Dense(units=1024,
                                name='fc_1',
                                activation="relu"))
model.add(tf.keras.layers.Dropout(rate=0.5))
model.add(tf.keras.layers.Dense(
    units=10, name='fc_2',
    activation='softmax'
))

tf.random.set_seed(1)
model.build(input_shape=[None, 28, 28, 1])
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

# model = tf.keras.models.load_model("model/model1.keras")
print(model.summary())

history = model.fit(
    mnist_train, epochs=NUM_EPOCHS,
    validation_data=mnist_valid,
    shuffle=True, verbose=1
)

model.save("model/model1.keras")


import numpy as np
import matplotlib.pyplot as plt


hist = history.history
x_arr = np.arange(len(hist['loss'])) + 1

fig = plt.figure(figsize=(12, 4))
ax = fig.add_subplot(1, 2, 1)
ax.plot(x_arr, hist['loss'], '-o', label='Train loss')
ax.plot(x_arr, hist['val_loss'], '--<', label='Validation loss')
ax.set_xlabel('Epoch', size=15)
ax.set_ylabel('Loss', size=15)
ax.legend(fontsize=15)
ax = fig.add_subplot(1, 2, 2)
ax.plot(x_arr, hist['accuracy'], '-o', label='Train acc.')
ax.plot(x_arr, hist['val_accuracy'], '--<', label='Validation acc.')
ax.legend(fontsize=15)
ax.set_xlabel('Epoch', size=15)
ax.set_ylabel('Accuracy', size=15)

#plt.savefig('figures/15_12.png', dpi=300)
plt.show()



pred = model.predict(test_images)
pred = tf.argmax(pred, axis=1)
pred = tf.cast(pred, dtype=tf.int32)


cnt = 25
miscl_img = test_images[test_labels != pred][:cnt]
correct_lab = test_labels[test_labels != pred][:cnt]
miscl_lab = pred[test_labels != pred][:cnt]


fig, ax = plt.subplots(nrows=5, ncols=5, sharex=True, sharey=True)
ax = ax.flatten()
for i in range(25):
    img = tf.reshape(miscl_img[i], [28, 28])
    ax[i].imshow(img, cmap='Greys', interpolation='nearest')
    ax[i].set_title('%d) t: %d p: %d' % (i+1, correct_lab[i], miscl_lab[i]))

ax[0].set_xticks([])
ax[0].set_yticks([])
plt.tight_layout()
#plt.savefig('images/12_09.png', dpi=300)
plt.show()





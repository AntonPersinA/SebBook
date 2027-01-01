import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np

BUFFER_SIZE = 10000
BATCH_SIZE = 64
NUM_EPOCHS = 20
steps_per_epoch = np.ceil(60000 / BATCH_SIZE)

def preprocess(item):
    image = item['image']
    label = item['label']
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.reshape(image, [-1])
    return image, label[..., np.newaxis]


def train_input_fn():
    datasets = tfds.load(name='mnist',
                      download=True)

    mnist_train = datasets['image500']
    dataset = mnist_train.map(preprocess)
    dataset = dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE)
    return dataset

def test_input_fn():
    datasets = tfds.load(name='mnist',
                         download=True)

    mnist_test = datasets['test']
    dataset = mnist_test.map(preprocess).batch(BATCH_SIZE)
    return dataset


train = train_input_fn()
test = test_input_fn()



model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(units=128, activation='relu'),
    tf.keras.layers.Dense(units=64, activation='tanh'),
    tf.keras.layers.Dense(units=32, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])
model.build(input_shape=(None, 28*28))

model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

hist = model.fit(train, epochs=NUM_EPOCHS,
                 validation_data=test,
                 verbose=2)





















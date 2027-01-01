import os
import tensorflow as tf
import numpy as np
import pathlib
import pickle


def load_anime(classes_num = 173, path='/home/anton/Загрузки/Файлы/JatBrainsIDEs/PyCharm/ML/Sebastian_Book/chapter_14/datasets/moeimouto-faces/moeimouto-faces/'):
    items = sorted(os.listdir( #classes_num это именно количество классов, не номер
        path=path))[1:]
    res_img = []
    res_label = []
    for idx, dir in enumerate(items): #из дир можно метки брать
        if idx > classes_num - 1:
            break
        imgdir_path = pathlib.Path(path + dir)
        file_list = sorted([str(path_) for path_ in
                            imgdir_path.glob("*.png")])
        for i, file in enumerate(file_list):
            img_raw = tf.io.read_file(file)
            img = tf.image.decode_image(img_raw, channels=3, dtype=tf.float32)
            img = tf.image.resize(img, [img_height, img_width])

            res_img.append(tf.cast(img, tf.float32))
            res_label.append(int(dir[: dir.find('_')]))
    return res_img, tf.cast(res_label, tf.float32)

class_num = 20
img_height = 64
img_width = 64
img, label = load_anime(classes_num=class_num)

save = False
if save:
  with open('/Sebastian_Book/chapter_14/datasets/binary32/img_moeimouto.pickle', 'wb') as f:
      pickle.dump(img, f)

  with open('/Sebastian_Book/chapter_14/datasets/binary32/label_moeimouto.pickle', 'wb') as f:
      pickle.dump(label, f)

BUFFER_SIZE = 20000
BATCH_SIZE = 32
NUM_EPOCHS = 30
TRAIN_SIZE = 0.8
steps_per_epoch = np.ceil(tf.shape(label)[0] / BATCH_SIZE)

import matplotlib.pyplot as plt
def show_image_subplot(image_data, label, want_label = 0):
    fig = plt.figure(figsize=(10, 5))
    cnt = 0
    for i in label:
        if (i == want_label):
            cnt += 1
            break
        cnt += 1
    s = 1
    for i in range(cnt, cnt + 6):
        ax = fig.add_subplot(2, 3, s)
        s += 1
        ax.set_xticks([])
        ax.set_yticks([])
        ax.imshow(image_data[i])
        ax.set_title(str(label.numpy()[i]), size=15)
    plt.show()

# show_image_subplot(img, label, want_label=0)

data = tf.data.Dataset.from_tensor_slices((img, tf.reshape(label, [-1, 1])))
img = None
label = None

data = data.shuffle(BUFFER_SIZE)
split_size = int(TRAIN_SIZE * len(data))
train_dataset = data.take(split_size).batch(BATCH_SIZE)
test_dataset = data.skip(split_size).batch(BATCH_SIZE)
data = None

activation = 'relu'
strides = 1
filter = 4
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(filters=filter*2, kernel_size=(3, 3), activation=activation, strides=(strides, strides),
                           padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.001), kernel_initializer=tf.keras.initializers.GlorotUniform()),
    tf.keras.layers.MaxPooling2D(pool_size=(2,2)),
    tf.keras.layers.Dropout(0.05),
    tf.keras.layers.Conv2D(filters=filter*4, kernel_size=(3, 3), activation=activation, strides=(strides, strides),
                           padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.001), kernel_initializer=tf.keras.initializers.GlorotUniform()),
    tf.keras.layers.MaxPooling2D(pool_size=(2,2)),
    tf.keras.layers.Dropout(0.1),
    tf.keras.layers.Conv2D(filters=filter*8, kernel_size=(3, 3), activation=activation, strides=(strides, strides),
                           padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.001), kernel_initializer=tf.keras.initializers.GlorotUniform()),
    tf.keras.layers.MaxPooling2D(pool_size=(2,2)),
    tf.keras.layers.Dropout(0.15),
    tf.keras.layers.Conv2D(filters=filter*16, kernel_size=(3, 3), activation=activation, strides=(strides, strides),
                           padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.001), kernel_initializer=tf.keras.initializers.GlorotUniform()),
    tf.keras.layers.MaxPooling2D(pool_size=(2,2)),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(units=1024, activation='relu'),
    # tf.keras.layers.Dense(units=512, activation='relu'),
    # tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(class_num, activation='softmax')
])
model.build(input_shape=(None, img_height, img_width, 3))
print(model.summary())

model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
              metrics=['accuracy'])

hist = model.fit(train_dataset, epochs=NUM_EPOCHS,
                 validation_data=test_dataset,
                 verbose=1)

model.save("model_save/model_18/model_64x64/model_2may.keras",
            overwrite=True,
            include_optimizer=True
)



















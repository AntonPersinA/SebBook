import tensorflow as tf
import tensorflow_datasets as tfds
import os
import numpy as np
import pathlib
import pickle


def load_anime(classes_num = 173, image_per_girl = 2, path='/home/anton/Загрузки/Файлы/JatBrainsIDEs/PyCharm/ML/Sebastian_Book/chapter_14/datasets/moeimouto-faces/moeimouto-faces/'):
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
            if i >= image_per_girl:
                break
            img_raw = tf.io.read_file(file)
            img = tf.image.decode_image(img_raw, channels=3, dtype=tf.float32)
            img = tf.image.resize(img, [img_height, img_width])

            res_img.append(tf.cast(img, tf.float32))
            res_label.append(int(dir[: dir.find('_')]))
    return res_img, tf.cast(res_label, tf.float32)

class_num = 1
img_height = 128
img_width = 128
img, label = load_anime(classes_num=class_num, image_per_girl=5)

import matplotlib.pyplot as plt
def show_image_subplot(image_data, label, want_label = 0):
    fig = plt.figure(figsize=(10, 5))
    cnt = 0
    if want_label != None:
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

print(tf.shape(img))
# show_image_subplot(img, label, want_label=None)


fig = plt.figure(figsize=(11, 6))

#Колонка 1
ax = fig.add_subplot(2, 5, 1)
ax.set_title('Обрезка\nдо граничной рамки', size=15)
ax.imshow(img[0])
ax = fig.add_subplot(2, 5, 6)
img_cropped = tf.image.crop_to_bounding_box(
    image=img[0],
    offset_height=30,#(сдвиг вниз относительно левого верхнего угла)
    offset_width=10,#(сдвиг вправо)
    target_height=64,
    target_width=64
)
ax.imshow(img_cropped)


#Колонка 2
ax = fig.add_subplot(2, 5, 2)
ax.set_title('Переворачивание\nпо горизонтали', size=15)
ax.imshow(img[1])
ax = fig.add_subplot(2, 5, 7)
img_flipped = tf.image.flip_left_right(img[1])
ax.imshow(img_flipped)


#Колонка 3
ax = fig.add_subplot(2, 5, 3)
ax.set_title("Подстройка\nконтрастности", size=15)
ax.imshow(img[2])
ax = fig.add_subplot(2, 5, 8)
img_contrast = tf.image.adjust_contrast(
    img[2], contrast_factor=2
)
ax.imshow(img_contrast)

#Колонка 4
ax = fig.add_subplot(2, 5, 4)
ax.set_title("Подстройка\nяркости", size=15)
ax.imshow(img[3])
ax = fig.add_subplot(2, 5, 9)
img_brightness = tf.image.adjust_brightness(
    img[3], delta=0.3
)
ax.imshow(img_brightness)


#Колонка 5
ax = fig.add_subplot(2, 5, 5)
ax.set_title("Обрезка относительно центра\nи изменение размера", size=15)
ax.imshow(img[4])
ax = fig.add_subplot(2, 5, 10)
img_central_crop = tf.image.central_crop(
    img[4], central_fraction=0.7
) #после этой функции высота и ширина станут 90 на 90 из первоначальных 128х128, поэтому далее resize
print(
    "img[4] shape: ", tf.shape(img[4]), '\n'
    "img_central_crop shape: ", tf.shape(img_central_crop)
)
img_resized = tf.image.resize(
    img_central_crop, size=(128, 128)
)
ax.imshow(img_resized)




plt.tight_layout()
plt.show()











#Комбинируем преобразования
tf.random.set_seed(1)

fig = plt.figure(figsize=(10, 8.3))
for i, item in enumerate(img[:3]):
    ax = fig.add_subplot(3, 4, i*4+1)
    ax.imshow(item)
    if i==0:
        ax.set_title("Original", size=15)

    ax = fig.add_subplot(3, 4, i*4+2)
    img_crop = tf.image.random_crop(item, size=(96,96,3))
    ax.imshow(img_crop)
    if i == 0:
        ax.set_title("Step 1: случайная обрезка", size=15)

    ax = fig.add_subplot(3, 4, i*4+3)
    img_flip = tf.image.random_flip_left_right(img_crop)
    ax.imshow(img_flip)
    if i == 0:
        ax.set_title("Step 2: random flip", size=15)

    ax = fig.add_subplot(3, 4, i*4+4)
    img_resize = tf.image.resize(img_flip, size=(128,128))
    ax.imshow(img_resize)
    if i == 0:
        ax.set_title("Step 3: resize", size=15)

plt.tight_layout()
plt.show()
















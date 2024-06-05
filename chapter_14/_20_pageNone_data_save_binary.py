import pickle
import os

import keras.layers
import tensorflow as tf
import numpy as np
import pathlib


def load_anime(classes_num = 173, path='/home/anton/PycharmProjects/pytorch_test1/Sebastian_Book/chapter_14/datasets/moeimouto-faces/moeimouto-faces/'):
    items = sorted(os.listdir( #classes_num это именно количество классов, не номер
        path=path))[1:]
    res_img = []
    res_label = []
    res_dict = {}
    for dir in items:
        res_dict[((dir[ :dir.find("_") ])[:3])] = dir[ dir.find("_") + 1: ]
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
    return res_img, tf.cast(res_label, tf.float32), res_dict

class_num = 173
img_height = 64
img_width = 64
img, label, dict = load_anime(classes_num=class_num)
print(tf.shape(label))

with open('/home/anton/PycharmProjects/pytorch_test1/Sebastian_Book/chapter_14/datasets/binary64/img_moeimouto64.pickle', 'wb') as f:
    pickle.dump(img, f)

with open('/home/anton/PycharmProjects/pytorch_test1/Sebastian_Book/chapter_14/datasets/binary64/label_moeimouto64.pickle', 'wb') as f:
    pickle.dump(label, f)


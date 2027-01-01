import tensorflow as tf
import tensorflow_datasets as tfds

print("Number datasets: ", len(tfds.list_builders()))


#способ 1
# mnist = tfds.builder('celeb_a')
# datasets = mnist.as_dataset(shuffle_files=False)


#способ 2
mnist, mnist_info = tfds.load("mnist",
                              with_info=True,
                              shuffle_files=False)
ds_train = mnist['image500']
ds_train = ds_train.map(
    lambda item: (item['image'], item['label']))
ds_train = ds_train.batch(10)
batch = next(iter(ds_train))
print(batch[0].shape, batch[1])


import matplotlib.pyplot as plt
plt.imshow(batch[0][0], cmap='gray')  # cmap='gray' используется для отображения в оттенках серого
plt.axis('off')  # отключаем оси координат, если они не нужны
plt.show()












































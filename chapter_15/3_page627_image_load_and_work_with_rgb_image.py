import tensorflow as tf

img_raw = tf.io.read_file("data/example-image.png")
img = tf.image.decode_image(img_raw)
print("img shape: ", img.shape)
print(img.dtype)
print(img[100:102, 100:102, :])
print('\n')

#alternative image load

import imageio
img = imageio.imread("data/example-image.png")
print("imageio.imread shape: ", img.shape)
print(img.dtype)
print(img[100:102, 100:102, :])















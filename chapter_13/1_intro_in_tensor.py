import tensorflow as tf
import numpy as np

np.set_printoptions(precision=3)

a = np.array([1, 2, 3], dtype=np.int32)
b = [4, 5, 6]

t_a = tf.convert_to_tensor(a)
t_b = tf.convert_to_tensor(b)

print(t_a)
print(t_b)




t_ones = tf.ones((2, 3))
print(t_ones)
print(t_ones.shape)
print(t_ones.numpy)





constant_tensor = tf.constant([1.2, 5, np.pi],
                              dtype=tf.float32)
print('\n', constant_tensor)










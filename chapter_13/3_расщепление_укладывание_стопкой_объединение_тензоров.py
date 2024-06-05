import tensorflow as tf
import numpy as np

np.set_printoptions(precision=3)



# Расщипление - при это общий размер должен быть кратным указанному количеству
tf.random.set_seed(1)
t = tf.random.uniform((6,))
# print(t.numpy(), '\n\n')
t_split = tf.split(t, num_or_size_splits=2) # на сколько расщеплять
# print([i.numpy() for i in t_split], '\n\n')


t = tf.random.uniform((5,))
# print(t.numpy(), '\n\n')
t_split = tf.split(t, num_or_size_splits=[3, 2])
# print([i.numpy() for i in t_split], '\n\n')








# Объединение

A = tf.ones((3,))
print(A.numpy())
B = tf.zeros((2,))
print(B.numpy(), '\n')
S = tf.concat([A, B], axis=0)
print(S.numpy(), '\n\n')

# Укладывание стопкой
A = tf.ones((3,))
print(A.numpy())
B = tf.zeros((3,))
print(B.numpy(), '\n')
S = tf.stack([A, B], axis=1)
print(S.numpy(), '\n\n')























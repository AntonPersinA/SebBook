import tensorflow as tf
import numpy as np

np.set_printoptions(precision=3)

#Преобразовать тип чисел внутри тензора
a = np.array([1, 2, 3], dtype=np.int32)
t_a = tf.convert_to_tensor(a)
# print(t_a)

t_a_new = tf.cast(t_a, tf.int64)
# print(t_a_new, '\n\n')



#Транспонирование тензора
t = tf.random.uniform(shape=(3, 5))
t_tr = tf.transpose(t)
# print(t.shape, '-->', t_tr.shape)
# print(t, '\n\n', t_tr, '\n\n')



#Изменение формы тензора(из одномерного в двумерный)
t = tf.zeros(shape=(30,))
t_reshape = tf.reshape(t, shape=(5, 6, 1))
# print(t.shape, '-->', t_reshape.shape, '\n\n')



#Удаление лишних измерений в тензоре
t = tf.zeros(shape=(1,2,1,4,1))
t_sqz = tf.squeeze(t, axis=(0, 2, 4))
# print(t.shape, '-->', t_sqz.shape, '\n\n')













#Генерация рандомных тензоров
tf.random.set_seed(1)
t1 = tf.random.uniform(shape=(5, 2),
                       minval=-1.0, maxval=1.0) #Числа из равномерного распределения
t2 = tf.random.normal(shape=(5, 2),
    mean=0.0, stddev=1.0) #Числа из нормального распределения
# print(t1, '\n\n')
# print(t2, '\n\n')



#Поэлементное умножение
t3 = tf.multiply(t1, t2).numpy()
# print(t3, '\n\n')




#Среднее по определенной оси
t4_ = tf.convert_to_tensor([
    [1, 2, 3],
    [4, -4, -3]
])
t4__ = tf.math.reduce_mean(tf.cast(t4_, tf.float32), axis=1)
# print(t4__, '\n\n')



#Сумма по определенной оси
t5_ = tf.convert_to_tensor([
    [1, 2, 3],
    [4, -4, -3]
])
t5__ = tf.math.reduce_sum(t5_, axis=0)
# print(t5__, '\n\n')



#Стандартное отклонение(корень из дисперсии) по определенной оси
t6_ = tf.convert_to_tensor([
    [1, 2, 3],
    [4, -4, -3]
])
t6__ = tf.math.reduce_std(tf.cast(t6_, tf.float32), axis=0)
# print(t6__, '\n\n')



#Матричное умножение
t5 = tf.linalg.matmul(t1, t2, transpose_b=True)
# print(t5.numpy(), '\n\n')

t5 = tf.linalg.matmul(t1, t2, transpose_a=True)
# print(t5.numpy(), '\n\n')





#Вычисление нормы l^p тензора. Например ниже L^5
norm_t1 = tf.norm(t1, ord=5, axis=1).numpy()
print(norm_t1)






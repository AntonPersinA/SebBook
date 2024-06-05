import tensorflow as tf
import numpy as np

np.set_printoptions(precision=3)

# Запихнуть тензор в объект типа dataset
a = [1.2, 3.4, 7.5, 4.1, 5.0, 1.0, .0, 5.3]
ds = tf.data.Dataset.from_tensor_slices(a)
print(ds)

for item in ds:
    print(item)



# Если нужно запихнуть порциями
print('\n\n')
ds_ = ds.batch(3)
for i, item in enumerate(ds_):
    print("batch_{}: ".format(i), item.numpy())


# Если нужно запихнуть порциями но нужно выкинуть пакет с недостающими данными
print('\n\n')
ds = ds.batch(3, drop_remainder=True)
for i, item in enumerate(ds):
    print("batch_{}: ".format(i), item.numpy())





print("\n\n")
# Если нужно построить набор данныз, обединяющий
# значения тензоров в один набор данных
# например объединить набор банных меток и признаков

tf.random.set_seed(1)
t_x = tf.random.uniform(shape=[4, 3], dtype=tf.float32)
t_y = tf.range(4)

for item in (t_x):
    print(item.numpy())

print("\n")
ds_x = tf.data.Dataset.from_tensor_slices(t_x)
ds_y = tf.data.Dataset.from_tensor_slices(t_y)

ds_joint = tf.data.Dataset.zip((ds_x, ds_y))
for example in ds_joint:
    print("x: ", example[0].numpy(),
          "y: ", example[1].numpy())



# Альтернативный метод
print("\n\n-----------------------------")
ds_joint = tf.data.Dataset.from_tensor_slices((t_x, t_y))
for example in ds_joint:
    print("x: ", example[0].numpy(),
          "y: ", example[1].numpy())


print('\n\n')
ds_trans = ds_joint.map(lambda x, y: (x*2 - 1.0, y))
for example in ds_trans:
    print("x: ", example[0].numpy(),
          "y: ", example[1].numpy())








print('\n\n')
# Тасование, создание пакетов и повторение
tf.random.set_seed(1)

# Тасование
ds = ds_joint.shuffle(buffer_size=len(t_x)) # В буфер кладутся элементы,
        # а потом в нем же тасуются. Например если буфер из 2 эл-ов,
        # то переставляться будут по два элемента(а могут не переставляться),
        # самое главное что по два
        # !!! большой размер буфера будет долго тасовать данные
        # !!! маленький размер плохо перетасует
for example in ds:
    print("x: ", example[0].numpy(),
          "y: ", example[1].numpy())




print("\n000000000000000000000000000000000000\n")

ds = ds_joint.batch(batch_size=3,
                    drop_remainder=False)
batch_x, batch_y = next(iter(ds))
print("batch_x:\n", batch_x.numpy())
print("batch_y:\n", batch_y.numpy())




# Вот как поторить разбитый набор данных на 2 раза
print("\n111111111111111111111111111111111111\n")

ds = ds_joint.batch(3).repeat(count=2)
for i, (batch_x, batch_y) in enumerate(ds):
    print(i, batch_x.shape, batch_y.numpy())



# Вот как разбить повторенный набор(порядок операций по сравнению с пред-м другой)
print("\n22222222222222222222222222222222222\n")

ds = ds_joint.repeat(count=2).batch(3)
for i, (batch_x, batch_y) in enumerate(ds):
    print(i, batch_x.shape, batch_y.numpy())




# Объединим создание пакетов тасование и повторение
tf.random.set_seed(1)

# Порядок 1: тасование -> создание пакета -> повторение
print("\n333333333333333333333333333333333333\n")

ds = ds_joint.shuffle(4).batch(2).repeat(3)
for i, (batch_x, batch_y) in enumerate(ds):
    print(i, batch_x.shape, batch_y.numpy())




# Порядок 2:  создание пакета -> тасование -> повторение
print("\n44444444444444444444444444444444444444\n")

ds = ds_joint.batch(2).shuffle(4).repeat(3)
for i, (batch_x, batch_y) in enumerate(ds):
    print(i, batch_x.shape, batch_y.numpy())






# Порядок 2:  создание пакета -> повторение -> тасование
print("\n555555555555555555555555555555555555555\n")

ds = ds_joint.batch(2).repeat(3).shuffle(4)
for i, (batch_x, batch_y) in enumerate(ds):
    print(i, batch_x.shape, batch_y.numpy())




















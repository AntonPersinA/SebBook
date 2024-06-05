import tensorflow as tf


@tf.function #делает из функции статистический граф TF
def compute_z(a, b, c):
    r1 = tf.subtract(a, b)
    r2 = tf.multiply(2, r1)
    z = tf.add(r2, c)
    return z

tf.print("scalar form:", compute_z(1, 2, 3))
#TF, как и питон, поддерживает полиморфизм, поэтому далее можно закинуть ему не скаляры а массивы
tf.print("rank 1 form:", compute_z([1], [2], [3]))








print("\n\n\n\n\n")
@tf.function(input_signature=(
        tf.TensorSpec(shape=[None], dtype=tf.int32),
        tf.TensorSpec(shape=[None], dtype=tf.int32),
        tf.TensorSpec(shape=[None], dtype=tf.int32)
))
def compute_z2(a, b, c):
    r1 = tf.subtract(a, b)
    r2 = tf.multiply(2, r1)
    z = tf.add(r2, c)
    return z

tf.print("rank 1 form:", compute_z2([1, 2], [2, 4], [3, 6]))






























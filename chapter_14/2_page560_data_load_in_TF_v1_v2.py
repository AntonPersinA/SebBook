import tensorflow as tf

print("\n"
      "v1 style"
      "\n")

#TF v1 style
g = tf.Graph()
with g.as_default():
    a = tf.compat.v1.placeholder(shape=None,
                                 dtype=tf.int32, name='tf_a')
    b = tf.compat.v1.placeholder(shape=None,
                                 dtype=tf.int32, name='tf_b')
    c = tf.compat.v1.placeholder(shape=None,
                                 dtype=tf.int32, name='tf_c')
    z = 2*(a-b)+c

with tf.compat.v1.Session(graph=g) as sess:
    feed_dict = {a:1, b:2, c:3}
    print("Result z =", sess.run(z, feed_dict=feed_dict))

with tf.compat.v1.Session(graph=g) as sess:
    feed_dict = {a:[1], b:[2], c:[3]}
    print("Result z =", sess.run(z, feed_dict=feed_dict))








#TF v2 style

def compute_z(a, b, c):
    r1 = tf.subtract(a, b)
    r2 = tf.multiply(2, r1)
    z = tf.add(r2, c)
    return z

print("\n\n\n"
      "v2 style"
      "\n")

tf.print("scalar input data:", compute_z(tf.constant(1, dtype=tf.int32),
                                         tf.constant(2, dtype=tf.int32),
                                         tf.constant(3, dtype=tf.int32)))

tf.print("scalar input data:", compute_z(1,
                                         2,
                                         3))

tf.print("rank 1 input data:", compute_z(tf.constant([1, 2], dtype=tf.int32),
                                         tf.constant([2, 4], dtype=tf.int32),
                                         tf.constant([3, 6], dtype=tf.int32)))

tf.print("rank 2 input data:\n", compute_z(
    tf.constant([[1, 2], [3, 4]], dtype=tf.int32),
    tf.constant([[2, 4], [6, 8]], dtype=tf.int32),
    tf.constant([[3, 6], [9, 12]], dtype=tf.int32),
))

tf.print("rank 3 input data:", compute_z([[[1]]], [[[2]]], [[[3]]]))









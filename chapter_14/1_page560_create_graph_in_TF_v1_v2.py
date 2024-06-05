import tensorflow as tf



#TF v1.x style

g = tf.Graph()
with g.as_default():
    a = tf.constant(value=1, name='a')
    b = tf.constant(2, name='b')
    c = tf.constant(3, name='c')
    z = 2*(a-b) + c

#выше определили статический граф, щас выполним его в сеансе
with tf.compat.v1.Session(graph=g) as sess:
    print("Result z =", sess.run(z))








import tensorflow as tf

#TF style v2
a = tf.constant(1, name='a')
b = tf.constant(1, name='b')
c = tf.constant(1, name='c')
z = 2*(a-b)+c
tf.print("Result z= ", z)



















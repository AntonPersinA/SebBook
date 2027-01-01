import tensorflow as tf

w = tf.Variable([1.0])
b = tf.Variable([0.5])
print(w.trainable, b.trainable)
print('\n\n\n')
x = tf.convert_to_tensor(
    [1.4]
)
y = tf.convert_to_tensor(
    [2.1]
)
with tf.GradientTape() as tape:
    tape.watch(x)
    z = tf.add(tf.multiply(w, x), b)
    loss = tf.reduce_sum(tf.square(y - z))

dloss_dw = tape.gradient(loss, w)
tf.print('dL/dw:', dloss_dw)


tf.print(2*x*(w*x+b-y))


#чтобы узнать градиент не обучаемых переменных нужно пременить tape.watch(x)
with tf.GradientTape() as tape:
    tape.watch(x)
    z = tf.add(tf.multiply(w, x), b)
    loss = tf.reduce_sum(tf.square(y - z))


dloss_dx = tape.gradient(loss, x)
tf.print('\ndL/dw:', dloss_dx)



tf.print(
    '\n\n\n'
)
# После вызова tape.gradient лента градиентов(набор данных о градиенте)
# по умолчанию автоматически очистится, чтобы освободить ресурсы
# поэтому, если мы хотим узнать градиент сразу несколько функций или
# сразу по нескольким переменным то необходимо сделать следующее

with tf.GradientTape(persistent=True) as tape:
    tape.watch(x)
    z = tf.add(tf.multiply(w, x), b)
    loss = tf.reduce_sum(tf.square(y - z))

dloss_dw = tape.gradient(loss, w)
tf.print('dL/dw:', dloss_dw)

dloss_dx = tape.gradient(loss, x)
tf.print('\ndL/dw:', dloss_dx)







tf.print('\n\n')
optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)
optimizer.apply_gradients(zip([dloss_dw, dloss_dx], [w, b]))
tf.print("new weight: ", w)
tf.print("new bias: ", b)



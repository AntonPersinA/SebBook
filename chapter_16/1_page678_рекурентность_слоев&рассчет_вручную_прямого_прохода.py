import tensorflow as tf
import keras
tf.random.set_seed(1)

rnn_layer = keras.layers.SimpleRNN(
    units=2, use_bias=True,
    return_sequences=True) # Если return_sequences=False
                # то вернет не последователность
                # а последний ее элемент
                # (вместо [о(0), о(1), о(2)] вернет о(2)

inputs = keras.Input(shape=(None, 5))
outputs = rnn_layer(inputs)
model = keras.Model(inputs, outputs)

w_xh, w_oo, b_h = rnn_layer.weights

print('W_xh shape:', w_xh.shape)
print('W_oo shape:', w_oo.shape)
print('b_h shape:', b_h.shape)






x_seq = tf.convert_to_tensor(
    [[1.0]*5,
     [2.0]*5,
     [3.0]*5],
    dtype=tf.float32
)

output_RNN = rnn_layer(tf.reshape(x_seq, shape=(1,3,5)))

output_man = []
for t in range(len(x_seq)):
    xt = tf.reshape(x_seq[t], (1, 5))
    print('\nTime step {} =>'.format(t))
    print('   Input           :', xt.numpy())

    ht = tf.matmul(xt, w_xh) + b_h
    print('   Hidden          :', ht.numpy())

    if t > 0:
        prev_o = output_man[t - 1]
    else:
        prev_o = tf.zeros(shape=(ht.shape))

    ot = ht + tf.matmul(prev_o, w_oo)
    ot = tf.math.tanh(ot)
    output_man.append(ot)
    print('   Output (manual) :', ot.numpy())
    print('   SimpleRNN output:'.format(t), output_RNN[0][t].numpy())

























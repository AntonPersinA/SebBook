import numpy as np

X_train = np.arange(10).reshape((10, 1))
y_train = np.array([1.0, 1.3, 3.1, 2.0, 5.0, 6.3, 6.6, 7.4, 8.0, 9.0])

from matplotlib import pyplot as plt
plt.plot(X_train, y_train, marker='o',
         markersize=5, label='X_train')
plt.xlabel("x") ; plt.ylabel("y")
plt.legend()
plt.tight_layout()
# plt.show()


X_train_norm = (X_train - np.mean(X_train)) / (np.std(X_train))
plt.plot(X_train_norm, y_train, marker='o',
         markersize=5, label='X_train_norm')
plt.xlabel("x") ; plt.ylabel("y")
plt.legend()
plt.tight_layout()
# plt.show()

import tensorflow as tf
ds_train_orig = tf.data.Dataset.from_tensor_slices(
    (tf.cast(X_train_norm, tf.float32),
     tf.cast(y_train, tf.float32))
)


class MyModel(tf.keras.Model):
    def __init__(self):
        super(MyModel, self).__init__()
        self.w = tf.Variable(0.0, name='weight', trainable=True)
        self.b = tf.Variable(0.0, name='bias', trainable=True)

    def call(self, x):
        return self.w * x + self.b

def loss_fn(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))

def train(model, inputs, outputs, learning_rate):
    with tf.GradientTape() as tape:
        current_loss = loss_fn(model(inputs), outputs)
    dW, db = tape.gradient(current_loss, [model.w, model.b])
    model.w.assign_sub(learning_rate * dW)
    model.b.assign_sub(learning_rate * db)

model = MyModel()

model.build(input_shape=(None, 1))
model.summary()




tf.random.set_seed(1)
num_epoch = 50
log_steps = 100
learning_rate = 0.001
batch_size = 1
steps_per_epoch = int(
    np.ceil(len(y_train) / batch_size)
)

ds_train = ds_train_orig.shuffle(buffer_size=len(y_train))
ds_train = ds_train.repeat(count=None)
ds_train = ds_train.batch(batch_size)
Ws, bs = [], []

for i, batch in enumerate(ds_train):
    if i >= steps_per_epoch * num_epoch:
        break
    Ws.append(model.w.numpy())
    bs.append(model.b.numpy())

    bx, by = batch
    loss_val = loss_fn(model(bx), by)

    train(model, bx, by, learning_rate=learning_rate)
    if i%log_steps == 0:
        print("Epoch: {:4d}, Step: {:2d}, Loss: {:6.4f}".format(
            int(i / steps_per_epoch), i, loss_val
        ))


print("Final weieght: ", model.w.numpy(), model.b.numpy())



X_test = np.linspace(0, 9, num=100).reshape((-1, 1))
X_test_norm = (X_test - np.mean(X_train)) / (np.std(X_train))
y_pred = model(tf.cast(X_test_norm, dtype=tf.float32))







fig = plt.figure(figsize=(13, 5))
ax = fig.add_subplot(1, 2, 1)
plt.plot(X_train_norm, y_train, 'o', markersize=10)
plt.plot(X_test_norm, y_pred, '--', lw=3)
plt.legend(['Training examples', 'Linear Reg.1'], fontsize=15)
ax.set_xlabel('x', size=15)
ax.set_ylabel('y', size=15)
ax.tick_params(axis='both', which='major', labelsize=15)

ax = fig.add_subplot(1, 2, 2)
plt.plot(Ws, lw=3)
plt.plot(bs, lw=3)
plt.legend(['Weight w', 'Bias unit b'], fontsize=15)
ax.set_xlabel('Iteration', size=15)
ax.set_ylabel('Value', size=15)
ax.tick_params(axis='both', which='major', labelsize=15)
#plt.savefig('ch13-linreg-1.pdf')

plt.show()
























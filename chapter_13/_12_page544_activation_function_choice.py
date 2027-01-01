import numpy as np


W = np.array([[1.1, 1.2, 0.8, 0.4],
              [0.2, 0.4, 1.0, 0.2],
              [0.6, 1.5, 1.2, 0.7]])

A = np.array([[1, 0.1, 0.4, 0.6]])
Z = np.dot(W, A[0])

print('Z output: ', Z)

def softmax(z):
    return np.exp(z) / np.sum(np.exp(z))

y_probas = softmax(Z)
print("y_probas: ", y_probas)



import tensorflow as tf
Z_tensor = tf.expand_dims(Z, axis=0)
Z_tensor = tf.keras.activations.softmax(Z_tensor)
print(Z_tensor)






#th(x) function

import matplotlib.pyplot as plt

def logistic(z):
    return 1.0 / (1.0 + np.exp(-z))

def tanh(z):
    e_p = np.exp(z)
    e_m = 1 / e_p
    return (e_p - e_m) / (e_p + e_m)

z = np.arange(-20, 20, 0.005)
log_act = logistic(z)
tanh_act = tanh(z)

plt.ylim([-1.5, 1.5])
plt.xlabel('input $z$')
plt.xlabel('activation $/phi(z)$')
plt.axhline(1, color='black', linestyle=':')
plt.axhline(0.5, color='black', linestyle=':')
plt.axhline(0, color='black', linestyle=':')
plt.axhline(-0.5, color='black', linestyle=':')
plt.axhline(-1, color='black', linestyle=':')
plt.plot(z, tf.keras.activations.tanh(z),
         linewidth=3, linestyle='--',
         color='blue', label='tanh')
plt.plot(z, tf.keras.activations.sigmoid(z),
         linewidth=3, linestyle='--',
         color='red', label='logistic')
plt.legend(loc='lower right')
plt.show()



from scipy.special import expit #tanh
print(expit([-20]))



a = tf.keras.activations.relu([-1., -0.5, -0.000000001,
                               0,
                               0.000000001, 0.5, 1])
print(a)

















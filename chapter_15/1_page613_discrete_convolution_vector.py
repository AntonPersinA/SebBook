import numpy as np
import tensorflow as tf

print('TensorFlow version:', tf.__version__)
print('NumPy version: ', np.__version__, '\n')


def conv1d(x, w, p=0, s=1):
    w_rot = np.array(w[::-1])
    x_padded = np.array(x)
    if p > 0:
        zero_pad = np.zeros(shape=p)
        x_padded = np.concatenate(
            [zero_pad, x_padded, zero_pad]
        )
    res = []
    for i in range(0, len(x_padded) - len(w_rot) + 1, s):
        res.append(np.sum(
            x_padded[i:i+w_rot.shape[0]] * w_rot))
    return np.array(res)


## Testing:
x = [1,2,3]
w = [-4,-5,-6]

p = 2
s = 1
print('Conv1d Implementation:',
      conv1d(x, w, p=p, s=s))

print('Numpy Results:',
      np.convolve(x, w, mode='same'))



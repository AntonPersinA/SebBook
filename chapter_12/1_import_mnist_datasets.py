import os
import struct
import numpy as np

def load_mnist(path, kind='image500'):
    labels_path = os.path.join(path,
                               '%s-labels-idx1-ubyte' % kind)
    images_path = os.path.join(path,
                               '%s-images-idx3-ubyte' % kind)
    with open(labels_path, 'rb') as lbpath:
        magic, n = struct.unpack('>II', lbpath.read(8))
        labels = np.fromfile(lbpath,
                             dtype=np.uint8)

    with open(images_path, 'rb') as impath:
        magic, num, rows, cols = struct.unpack('>IIII', impath.read(16))

        images = np.fromfile(impath, dtype=np.uint8).reshape(
            len(labels), 784)
        images = ((images / 255.0) - 0.5) * 2
    return images, labels

# X_train, y_train = load_mnist('', kind='mnist_dataset/image500')
# X_test, y_test = load_mnist('', kind='mnist_dataset/t10k')



import matplotlib.pyplot as plt

def show_images(X_train):
    fig, ax = plt.subplots(nrows=2, ncols=5,
                           sharex=True, sharey=True)
    ax = ax.flatten()
    for i in range(10):
        img = X_train[y_train == i][0].reshape(28, 28)
        ax[i].imshow(img, cmap='Greys')

    ax[0].set_xticks([])
    ax[0].set_yticks([])
    plt.tight_layout()
    plt.show()

# show_images(X_train)
# plt.imshow(X_train[y_train == 0][0].reshape(28, 28), cmap='Greys')
# plt.show()

import numpy as np
def np_savez_compressed(name, X_train, y_train, X_test, y_test):
    np.savez_compressed(name,
                        X_train=X_train,
                        y_train=y_train,
                        X_test=X_test,
                        y_test=y_test)

# np_savez_compressed('mnist_scaled.npz', X_train, y_train, X_test, y_test)



def np_loadz_compressed(name):
    return np.load(name)

mnist = np.load('mnist_scaled.npz')
print(mnist.files)
print(mnist['X_train'].shape)

X_train, y_train, X_test, y_test = \
    [mnist[f] for f in mnist.files]












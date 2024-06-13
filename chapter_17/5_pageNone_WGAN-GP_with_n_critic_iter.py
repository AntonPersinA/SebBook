import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import keras
import time





mnist_bldr = tfds.builder('mnist')
mnist_bldr.download_and_prepare()
mnist = mnist_bldr.as_dataset(shuffle_files=False)

def preprocess(ex, mode='uniform'):
    image = ex['image']
    image = tf.image.convert_image_dtype(image, tf.float32)

    image = image*2 - 1.0
    if mode == 'uniform':
        input_z = tf.random.uniform(
            shape=(z_size,), minval=-1.0, maxval=1.0)
    elif mode == 'normal':
        input_z = tf.random.normal(shape=(z_size,))
    return input_z, image




num_epochs = 10
batch_size = 128
image_size = (28, 28)
z_size = 20
mode_z = 'uniform'
lambda_gp = 10.0
plt_count = 64

tf.random.set_seed(1)
np.random.seed(1)

## Set-up the dataset
mnist_trainset = mnist['image500']
mnist_trainset = mnist_trainset.map(preprocess)

mnist_trainset = mnist_trainset.shuffle(10000)
mnist_trainset = mnist_trainset.batch(
    batch_size, drop_remainder=True)



if len(tf.config.list_physical_devices('GPU')):
    device_name = tf.test.gpu_device_name()
else:
    device_name = 'cpu:0'

print("device name is: ", device_name)








def make_dcgan_generator(
        z_size=20,
        output_size=(28, 28, 1),
        n_filters=128):

    model = keras.Sequential([
        keras.layers.Input(shape=(z_size,)),

        keras.layers.Dense(
            units=n_filters*7*7,
            use_bias=True #False
        ),
        keras.layers.BatchNormalization(),
        keras.layers.LeakyReLU(),
        keras.layers.Reshape((7,
                              7,
                              n_filters)),

        keras.layers.Conv2DTranspose(filters=n_filters, kernel_size=(5, 5),
                                     strides=(1, 1), padding="same", use_bias=True), #False
        keras.layers.BatchNormalization(),
        keras.layers.LeakyReLU()
    ])


    model.add(
        keras.layers.Conv2DTranspose(
            filters=n_filters//2, kernel_size=(5, 5),
            strides=(2, 2), padding="same",
            use_bias=False
        )
    )
    model.add(keras.layers.BatchNormalization())
    model.add(keras.layers.LeakyReLU())
    model.add(
        keras.layers.Conv2DTranspose(
            filters=n_filters//4, kernel_size=(5, 5),
            strides=(2, 2), padding="same",
            use_bias=False
        )
    )
    model.add(keras.layers.BatchNormalization())
    model.add(keras.layers.LeakyReLU())


    model.add(
        keras.layers.Conv2DTranspose(
            filters=output_size[2], kernel_size=(5, 5),
            strides=(1, 1), padding="same", use_bias=False,
            activation="tanh"
        )
    )
    return model


def make_dcgan_discriminator(
        input_size=(28, 28, 1),
        n_filters=64):
    model = keras.Sequential([
        keras.layers.Input(shape=input_size),
        keras.layers.Conv2D(
            filters=n_filters, kernel_size=(5, 5),
            strides=(1, 1), padding="same", use_bias=True
        ),
        keras.layers.BatchNormalization(),
        keras.layers.LeakyReLU()
    ])


    model.add(keras.layers.Conv2D(
        filters=n_filters//2, kernel_size=(5, 5),
        strides=(2, 2), padding="same", use_bias=False
    ))
    model.add(keras.layers.BatchNormalization()),
    model.add(keras.layers.LeakyReLU()),
    model.add(keras.layers.Dropout(rate=0.3))

    model.add(keras.layers.Conv2D(
        filters=n_filters//4, kernel_size=(5, 5),
        strides=(2, 2), padding="same", use_bias=False
    ))
    model.add(keras.layers.BatchNormalization()),
    model.add(keras.layers.LeakyReLU()),
    model.add(keras.layers.Dropout(rate=0.3))

    model.add(
        keras.layers.Conv2D(
            filters=1, kernel_size=(7, 7),
            padding="valid", use_bias=True
        )
    )
    model.add(keras.layers.Reshape((1,)))
    return model






## Set-up the model
with tf.device(device_name):
    gen_model = make_dcgan_generator(
        z_size=20,
        output_size=(28, 28, 1),
        n_filters=16)
    # gen_model.build(input_shape=(None, z_size))
    gen_model.summary()

    disc_model = make_dcgan_discriminator()
    # disc_model.build(input_shape=(None, np.prod(image_size)))
    disc_model.summary()




g_optimizer = tf.keras.optimizers.Adam(0.0002)
d_optimizer = tf.keras.optimizers.Adam(0.0002)

if mode_z == 'uniform':
    fixed_z = tf.random.uniform(
        shape=(plt_count, z_size),
        minval=-1, maxval=1)
else:
    fixed_z = tf.random.normal(
        shape=(plt_count, z_size))

def create_samples(g_model, input_z):
    g_output = g_model(input_z, training=False)
    images = tf.reshape(g_output, (plt_count, *image_size))
    return (images+1)/2.0

all_losses = []
epoch_samples = []

start_time = time.time()







for epoch in range(1, num_epochs + 1):
    epoch_losses = []
    mnist_trainset = mnist_trainset.shuffle(30000)

    for i, (input_z, input_real) in enumerate(mnist_trainset):

        with (tf.GradientTape() as d_tape,
              tf.GradientTape() as g_tape):
            g_output = gen_model(input_z, training=True)

            d_critics_real = disc_model(input_real, training=True)
            d_critics_fake = disc_model(g_output, training=True)

            g_loss = -tf.math.reduce_mean(d_critics_fake)
            d_loss_real = -tf.math.reduce_mean(d_critics_real)
            d_loss_fake = tf.math.reduce_mean(d_critics_fake)
            d_loss = d_loss_real + d_loss_fake

            # GP computatinal
            with tf.GradientTape() as gp_tape:
                alpha = tf.random.uniform(
                    shape=[d_critics_real.shape[0], 1, 1, 1],
                    minval=0.0, maxval=1.0)
                interpolated = (
                        alpha * input_real + (1 - alpha) * g_output)
                gp_tape.watch(interpolated)
                d_critics_intp = disc_model(interpolated)

            grads_intp = gp_tape.gradient(
                d_critics_intp, [interpolated,]
            )[0]

            grads_intp_12 = tf.sqrt(
                tf.reduce_sum(tf.square(grads_intp),
                              axis=[1, 2, 3])
            )

            grad_penalty = tf.reduce_mean(tf.square(
                grads_intp_12 - 1.0
            ))

            d_loss = d_loss + lambda_gp * grad_penalty

        d_grads = d_tape.gradient(d_loss,
                                  disc_model.trainable_variables)
        d_optimizer.apply_gradients(grads_and_vars=zip(d_grads,
                                    disc_model.trainable_variables))

        g_grads = g_tape.gradient(g_loss,
                                  gen_model.trainable_variables)
        g_optimizer.apply_gradients(
            grads_and_vars=zip(g_grads,
                               gen_model.trainable_variables)
        )

        epoch_losses.append(
            (g_loss.numpy(), d_loss.numpy(),
            d_loss_real.numpy(), d_loss_fake.numpy())
        )
        if i == 10:
            break

    all_losses.append(epoch_losses)

    print('Epoch {:-3d} | ET {:.2f} min | Avg Losses >>'
          ' G/D {:6.2f}/{:6.2f} [D-Real: {:6.2f} D-Fake: {:6.2f}]'
          .format(epoch, (time.time() - start_time)/60,
                  *list(np.mean(all_losses[-1], axis=0)))
    )
    epoch_samples.append(
        create_samples(gen_model, fixed_z).numpy()
    )


    plt.figure(figsize=(10, 10))
    plt.title("epoch: " + str(epoch), size=30)

    for i, item in enumerate(epoch_samples[-1]):
        plt.subplot(8, 8, i+1)  # Corrected layout
        plt.imshow(item, cmap='gray')  # Assuming grayscale images
        plt.axis('off')
    plt.tight_layout()
    # plt.savefig("plt/epoch" + str(epoch) + ".png")
    plt.show()
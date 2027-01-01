import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import keras


def preprocess(ex, mode='uniform'):
    global input_z
    image = ex['image']
    image = tf.image.convert_image_dtype(image, tf.float32)

    image = image * 2 - 1.0
    if mode == 'uniform':
        input_z = tf.random.uniform(
            shape=(z_size,), minval=-1.0, maxval=1.0)
    else:
        input_z = tf.random.normal(shape=(z_size,))
    return input_z, image




mnist_bldr = tfds.builder('mnist')
mnist_bldr.download_and_prepare()
mnist = mnist_bldr.as_dataset(shuffle_files=False)



import time
num_epoch = 20
batch_size = 64
image_size = (28, 28)
z_size = 20
buffer_size = 30000
mode_z = 'uniform'

gen_hidden_layers = 1
gen_hidden_units = 100
disc_hidden_layers = 1
disc_hidden_units = 100

tf.random.set_seed(1)
np.random.seed(1)

if mode_z == 'uniform':
    fixed_z = tf.random.uniform(
        shape=(batch_size, z_size),
        minval=-1.0, maxval=1.0
    )
else:
    fixed_z = tf.random.normal(
        shape=(batch_size, z_size)
    )






def create_samples(g_model, input_z):
    g_output = g_model(input_z, training=False)
    images = tf.reshape(g_output, (batch_size, *image_size))
    return (images+1)/2.0


mnist_trainset = mnist['image500']
mnist_trainset = mnist_trainset.map(
    lambda ex: preprocess(ex, mode=mode_z)
)


mnist_trainset = mnist_trainset.shuffle(buffer_size)
mnist_trainset = mnist_trainset.batch(
    batch_size, drop_remainder=True
)




if len(tf.config.list_physical_devices('GPU')):
    device_name = tf.test.gpu_device_name()
else:
    device_name = 'cpu:0'

print("device name is: ", device_name)







def make_dcgan_generator(
        z_size=20,
        output_size=(28, 28, 1),
        n_filters=128,
        n_blocks=2):
    size_factor = 2**n_blocks
    hidden_size = (output_size[0]//size_factor,
                   output_size[1]//size_factor)

    model = keras.Sequential([
        keras.layers.Input(shape=(z_size,)),

        keras.layers.Dense(
            units=n_filters*np.prod(hidden_size),
            use_bias=True #False
        ),
        keras.layers.BatchNormalization(),
        keras.layers.LeakyReLU(),
        keras.layers.Reshape((hidden_size[0],
                              hidden_size[1],
                              n_filters)),

        keras.layers.Conv2DTranspose(filters=n_filters, kernel_size=(5, 5),
                                     strides=(1, 1), padding="same", use_bias=True), #False
        keras.layers.BatchNormalization(),
        keras.layers.LeakyReLU()
    ])

    nf = n_filters
    for i in range(n_blocks):
        nf //= 2
        if nf < 4:
            nf = 4
        model.add(
            keras.layers.Conv2DTranspose(
                filters=nf, kernel_size=(5, 5),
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
        n_filters=64,
        n_blocks=2):
    model = keras.Sequential([
        keras.layers.Input(shape=input_size),
        keras.layers.Conv2D(
            filters=n_filters, kernel_size=(5, 5),
            strides=(1, 1), padding="same", use_bias=True
        ),
        keras.layers.BatchNormalization(),
        keras.layers.LeakyReLU()
    ])

    nf = n_filters
    for i in range(n_blocks):
        nf = nf*2
        model.add(keras.layers.Conv2D(
            filters=nf, kernel_size=(5, 5),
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






gen_model = make_dcgan_generator()
gen_model.summary()

print("\n\n\n")
disc_model = make_dcgan_discriminator()
disc_model.summary()





loss_fn = keras.losses.BinaryCrossentropy(from_logits=True)
g_optimizer = keras.optimizers.Adam()
d_optimizer = keras.optimizers.Adam()

all_losses = []
all_d_vals = []
epoch_samples = []


start_time = time.time()
for epoch in range(1, num_epoch + 1):
    epoch_loses, epoch_d_vals = [], []

    for i, (input_z, input_real) in enumerate(mnist_trainset):

        with tf.GradientTape() as g_tape:
            g_output = gen_model(input_z)
            d_logits_fake = disc_model(g_output, training=True)
            labels_real = tf.ones_like(d_logits_fake)
            g_loss = loss_fn(y_true=labels_real, y_pred=d_logits_fake)

        #gradient calculus for G
        g_grad = g_tape.gradient(g_loss,
                                 gen_model.trainable_variables)

        # gradient decent
        g_optimizer.apply_gradients(
            grads_and_vars=zip(g_grad,
                               gen_model.trainable_variables)
        )

        with tf.GradientTape() as d_tape:
            d_logits_real = disc_model(input_real,
                                       training=True)
            d_labels_real = tf.ones_like(d_logits_real)
            d_loss_real = loss_fn(
                y_true=d_labels_real, y_pred=d_logits_real
            )


            d_logits_fake = disc_model(g_output,
                                       training=True)
            d_labels_fake = tf.zeros_like(d_logits_fake)
            d_loss_fake = loss_fn(
                y_true=d_labels_fake, y_pred=d_logits_fake
            )

            d_loss = d_loss_fake + d_loss_real

        d_grads = d_tape.gradient(d_loss,
                                  disc_model.trainable_variables)
        d_optimizer.apply_gradients(
            grads_and_vars=zip(d_grads,
                               disc_model.trainable_variables)
        )

        epoch_loses.append(
            (g_loss.numpy(), d_loss.numpy(),
            d_loss_real.numpy(), d_loss_fake.numpy())
        )


        d_probs_real = tf.reduce_mean(tf.sigmoid(d_logits_real))
        d_probs_fake = tf.reduce_mean(tf.sigmoid(d_logits_fake))

        epoch_d_vals.append((d_probs_real.numpy(),
                            d_probs_fake.numpy()))



    all_losses.append(epoch_loses)
    all_d_vals.append(epoch_d_vals)
    print(
        'Epoch {:03d} | ET {:.2f} min | Avg Losses >>'
        ' G/D {:.4f}/{:.4f} [D-Real: {:.4f} D-Fake: {:.4f}]'
        .format(
            epoch, (time.time() - start_time) / 60,
            *list(np.mean(all_losses[-1], axis=0))))
    epoch_samples.append(
        create_samples(gen_model, fixed_z).numpy()
    )
    plt.figure(figsize=(10, 10))
    plt.title("epoch: " + str(epoch), size=30)

    for i, item in enumerate(epoch_samples[-1]):
        plt.subplot(8, 8, i + 1)  # Corrected layout
        plt.imshow(item, cmap='gray')  # Assuming grayscale images
        plt.axis('off')
    plt.tight_layout()
    # plt.savefig("plt/epoch" + str(epoch) + ".png")
    plt.show()

gen_model.save("/home/anton/Загрузки/Файлы/JatBrainsIDEs/PyCharm/ML/Sebastian_Book/chapter_17/model/dc_gen_model2.keras")
disc_model.save("/home/anton/Загрузки/Файлы/JatBrainsIDEs/PyCharm/ML/Sebastian_Book/chapter_17/model/dc_disc_model2.keras")







































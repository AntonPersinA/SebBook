import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import pandas as pd

df = pd.read_csv("movie_data.csv", encoding="utf-8")

target = df.pop("sentiment")
ds_raw = tf.data.Dataset.from_tensor_slices(
    (df.values, target.values)
)


BUFFER_SIZE = 50000
TRAIN_SIZE = 20000 #20000
TEST_SIZE = 25000

tf.random.set_seed(1)
ds_raw = ds_raw.shuffle(
    BUFFER_SIZE, reshuffle_each_iteration=False
)


ds_raw_test = ds_raw.take(TEST_SIZE)
ds_raw_train_valid = ds_raw.skip(TEST_SIZE)
ds_raw_train = ds_raw_train_valid.take(TRAIN_SIZE)
ds_raw_valid = ds_raw_train_valid.skip(TRAIN_SIZE) # TRAIN_SIZE



from collections import Counter

def preprocess_datasets(
        ds_raw_train,
        ds_raw_valid,
        ds_raw_test,
        max_sequence_length=None,
        batch_size=32):
    ## Step 2: find unique words

    try:
        tokenizer = tfds.features.text.Tokenizer()
    except AttributeError:
        tokenizer = tfds.deprecated.text.Tokenizer()
    token_counts = Counter()

    for example in ds_raw_train:
        tokens = tokenizer.tokenize(example[0].numpy()[0])
        if max_sequence_length is not None:
            tokens = tokens[-max_sequence_length:]
        token_counts.update(tokens)

    print('Vocab-size:', len(token_counts))

    ## Step 3: endoding each unique token into integers

    try:
        encoder = tfds.features.text.TokenTextEncoder(token_counts)
    except AttributeError:
        encoder = tfds.deprecated.text.TokenTextEncoder(token_counts)

    def encode(text_tensor, label):
        text = text_tensor.numpy()[0]
        encoded_text = encoder.encode(text)
        if max_seq_length is not None:
            encoded_text = encoded_text[-max_seq_length:]
        return encoded_text, label

    def encode_map_fn(text, label):
        return tf.py_function(encode, inp=[text, label],
                              Tout=(tf.int64, tf.int64))

    ds_train = ds_raw_train.map(encode_map_fn)
    ds_valid = ds_raw_valid.map(encode_map_fn)
    ds_test = ds_raw_test.map(encode_map_fn)

    ## Step 4: batching the datasets
    train_data = ds_train.padded_batch(
        batch_size, padded_shapes=([-1], []))

    valid_data = ds_valid.padded_batch(
        batch_size, padded_shapes=([-1], []))

    test_data = ds_test.padded_batch(
        batch_size, padded_shapes=([-1], []))

    return (train_data, valid_data,
            test_data, len(token_counts))






from tensorflow.keras.layers import Embedding
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import GRU
from tensorflow.keras.layers import Bidirectional

def build_rnn_model(embedding_dim, vocab_size,
                    recurrent_type='SimpleRNN',
                    n_recurrent_units=64,
                    n_recurrent_layers=1,
                    bidirectional=True):
    tf.random.set_seed(1)

    # build the model
    model = tf.keras.Sequential()

    model.add(
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            name='embed-layer')
    )

    for i in range(n_recurrent_layers):
        return_sequences = (i < n_recurrent_layers - 1)

        if recurrent_type == 'SimpleRNN':
            recurrent_layer = SimpleRNN(
                units=n_recurrent_units,
                return_sequences=return_sequences,
                name='simprnn-layer-{}'.format(i))
        elif recurrent_type == 'LSTM':
            recurrent_layer = LSTM(
                units=n_recurrent_units,
                return_sequences=return_sequences,
                name='lstm-layer-{}'.format(i))
        elif recurrent_type == 'GRU':
            recurrent_layer = GRU(
                units=n_recurrent_units,
                return_sequences=return_sequences,
                name='gru-layer-{}'.format(i))

        if bidirectional:
            recurrent_layer = Bidirectional(
                recurrent_layer, name='bidir-' + recurrent_layer.name)

        model.add(recurrent_layer)

    model.add(tf.keras.layers.Dense(64, activation='relu'))
    model.add(tf.keras.layers.Dense(1, activation='sigmoid'))

    return model







batch_size = 32
embedding_dim = 20
max_seq_length = 100
epoch = 10
learning_rate = 1e-3
recurrent_type = "LSTM"
n_recurrent_units = 64
n_recurrent_layers = 1

train_data, valid_data, test_data, n = preprocess_datasets(
    ds_raw_train, ds_raw_valid, ds_raw_test,
    batch_size=batch_size,
    max_sequence_length=max_seq_length
)


vocab_size = n + 2

rnn_model = build_rnn_model(
    embedding_dim, vocab_size,
    recurrent_type=recurrent_type,
    n_recurrent_units=n_recurrent_units,
    n_recurrent_layers=n_recurrent_layers,
    bidirectional=True)
rnn_model.build(input_shape=(None, None))
rnn_model.summary()




rnn_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
                  metrics=['accuracy'])


history = rnn_model.fit(
    train_data,
    validation_data=valid_data,
    epochs=epoch)




results = rnn_model.evaluate(test_data)

print('Test Acc.: {:.2f}%'.format(results[1]*100))
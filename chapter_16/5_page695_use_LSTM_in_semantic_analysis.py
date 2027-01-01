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

try:
    tokenizer = tfds.features.text.Tokenizer()
except AttributeError:
    tokenizer = tfds.deprecated.text.Tokenizer()
token_counts = Counter()

for example in ds_raw_train:
    tokens = tokenizer.tokenize(example[0].numpy()[0])
    token_counts.update(tokens)

print('Vocab-size:', len(token_counts))


try:
    encoder = tfds.features.text.TokenTextEncoder(token_counts)
except AttributeError:
    encoder = tfds.deprecated.text.TokenTextEncoder(token_counts)



def encode(text_tensor, label):
    text = text_tensor.numpy()[0]
    encoded_text = encoder.encode(text)
    return encoded_text, label

def encode_map_fn(text, label):
    return tf.py_function(encode, inp=[text, label],
                          Tout=(tf.int64, tf.int64))


ds_train = ds_raw_train.map(encode_map_fn)
ds_valid = ds_raw_valid.map(encode_map_fn)
ds_test = ds_raw_test.map(encode_map_fn)



BATCH_SIZE = 32
EMBEDDING_DIM = 20 #output_dim
EPOCH = 5

VOCAB_SIZE = len(token_counts) + 2 #it variable input_dim
print('Vocab-size:', VOCAB_SIZE)

train_data = ds_train.padded_batch(
    BATCH_SIZE, padded_shapes=([-1],[]))

valid_data = ds_valid.padded_batch(
    BATCH_SIZE, padded_shapes=([-1],[]))

test_data = ds_test.padded_batch(
    BATCH_SIZE, padded_shapes=([-1],[]))



import keras




bi_lstm_model = keras.Sequential()
bi_lstm_model.add(keras.layers.Embedding(
    input_dim=VOCAB_SIZE,
    output_dim=EMBEDDING_DIM,
    name="embed_layer")
)
bi_lstm_model.add(keras.layers.Bidirectional(
    keras.layers.LSTM(48, name="lstm-layer1", return_sequences=True),
    name='bidir-lstm1', merge_mode="mul"
))
bi_lstm_model.add(keras.layers.Bidirectional(
    keras.layers.LSTM(64, name="lstm-layer2", return_sequences=False),
    name='bidir-lstm2', merge_mode="concat"
))
# bi_lstm_model.add(keras.layers.GlobalMaxPooling1D())
bi_lstm_model.add(keras.layers.Dense(units=64, activation='sigmoid'))
bi_lstm_model.add(keras.layers.Dense(units=1, activation='sigmoid'))
bi_lstm_model.build(input_shape=(None, None))

bi_lstm_model.summary()



bi_lstm_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=keras.losses.BinaryCrossentropy(from_logits=False),
    metrics=["accuracy"]
)
history = bi_lstm_model.fit(
    train_data,
    validation_data=valid_data,
    epochs=EPOCH, verbose=1
)

test_results = bi_lstm_model.evaluate(test_data)
print("test accuracy: {:.2f}%".format(test_results[1]*100))



























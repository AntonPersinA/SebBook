import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import pandas as pd

df = pd.read_csv("movie_data.csv", encoding="utf-8")

target = df.pop("sentiment")
ds_raw = tf.data.Dataset.from_tensor_slices(
    (df.values, target.values)
)

for ex in ds_raw.take(3):
    print(ex[0].numpy()[0][:50], ex[1])

BUFFER_SIZE = 50000
TRAIN_SIZE = 20000
TEST_SIZE = 25000

tf.random.set_seed(1)
ds_raw = ds_raw.shuffle(
    BUFFER_SIZE, reshuffle_each_iteration=False
)


ds_raw_test = ds_raw.take(TEST_SIZE)
ds_raw_train_valid = ds_raw.skip(TEST_SIZE)
ds_raw_train = ds_raw_train_valid.take(TRAIN_SIZE)
ds_raw_valid = ds_raw_train_valid.skip(TRAIN_SIZE)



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

example_str = 'This is an example!'
print(encoder.encode(example_str))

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


for example in ds_train.shuffle(1000).take(5):
    print("sequence len: ", example[0].shape)




BATCH_SIZE = 32


train_data = ds_train.padded_batch(
    BATCH_SIZE, padded_shapes=([-1],[]))

valid_data = ds_valid.padded_batch(
    BATCH_SIZE, padded_shapes=([-1],[]))

test_data = ds_test.padded_batch(
    BATCH_SIZE, padded_shapes=([-1],[]))

















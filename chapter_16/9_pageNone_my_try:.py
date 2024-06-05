import os
import glob

seq_length = 40 #длина текста, скармливаемая в модель
BATCH_SIZE = 64
BUFFER_SIZE = 10000


embedding_dim = 128 # 256
rnn_units = 512 # 512
learning_rate = 1e-3
epochs = 5


def data_get(path="/home/anton/PycharmProjects/pytorch_test1/Sebastian_Book"):
    arr = sorted(os.listdir(path=path))
    filtered_arr = [s for s in arr if "chapter" in s]

    res_files_to_read = []
    for i in filtered_arr:
        files_name = glob.glob(path + "/" + i + "/*")
        for j in files_name:
            if ".py" in j:
                res_files_to_read.append(j)

    result = ""
    for i in res_files_to_read:
        a = open(i, 'r')
        result += (a.read() + "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n")
    return result


text = data_get(path="/home/anton/PycharmProjects/pytorch_test1/Sebastian_Book")


import pickle
with open('/home/anton/PycharmProjects/pytorch_test1/Sebastian_Book/chapter_16/data/SebBookCodeTextData', 'wb') as f:
    pickle.dump(text, f)

char_set = set(text)

print("Text len: ", len(text))
print("Unique cnt: ", len(char_set))

import numpy as np


chars_sorted = sorted(char_set)
char2int = {ch:i for i, ch in enumerate(chars_sorted)}
char_array = np.array(chars_sorted)

text_encoded = np.array(
    [char2int[ch] for ch in text], dtype=np.int32
)





import tensorflow as tf
tf.random.set_seed(1)

ds_text_encoded = tf.data.Dataset.from_tensor_slices(text_encoded)


chunk_size = seq_length + 1
ds_chunks = ds_text_encoded.batch(chunk_size, drop_remainder=True)

def split_input_target(chunk):
    input_seq = chunk[:-1]
    target_seq = chunk[1:]
    return input_seq, target_seq


ds_sequences = ds_chunks.map(split_input_target)
ds = ds_sequences.shuffle(BUFFER_SIZE).batch(BATCH_SIZE)




import keras

def build_model(vocab_size, embedding_dim, rnn_units):
    model = keras.Sequential([
        keras.layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim),
        keras.layers.LSTM(
            units=rnn_units,
            return_sequences=True),
        keras.layers.Dense(units=vocab_size)
    ])
    return model


charset_size = len(char_array)





model = build_model(
    vocab_size=charset_size,
    embedding_dim=embedding_dim,
    rnn_units=rnn_units
)
model.build(input_shape=(None, None))
model.summary()


model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True)
)


model.load_weights("save_model/model(9).keras")
# model.fit(ds, epochs=epochs)
# model.save("save_model/model(9).keras")








def sample(model, starting_str,
           len_generated_text=500,
           max_input_length=40,
           scale_factor=1.0): # уравнивает вероятности если делать меньше
    encoded_input = [char2int[s] for s in starting_str]
    encoded_input = tf.reshape(encoded_input, (1, -1))

    generated_str = starting_str

    for i in range(len_generated_text):
        logits = model(encoded_input)
        logits = tf.squeeze(logits, 0)

        scaled_logits = logits * scale_factor
        new_char_indx = tf.random.categorical(scaled_logits, num_samples=1)

        new_char_indx = tf.squeeze(new_char_indx)[-1].numpy()

        generated_str += str(char_array[new_char_indx])

        new_char_indx = tf.expand_dims([new_char_indx], 0)
        encoded_input = tf.concat(
            [encoded_input, new_char_indx], axis=1
        )
        encoded_input = encoded_input[:, -max_input_length:]

    return generated_str

print(sample(model, starting_str="import tensorflow as tf"))
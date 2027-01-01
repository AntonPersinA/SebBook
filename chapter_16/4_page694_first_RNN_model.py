from tensorflow.keras import Sequential
from keras.layers import Embedding
from keras.layers import SimpleRNN
from keras.layers import Dense

BATCH_SIZE = 32
EMBEDDING_DIM = 32 #output_dim
VOCAB_SIZE = 1000 #input_dim


model = Sequential()
model.add(Embedding(input_dim=VOCAB_SIZE, output_dim=EMBEDDING_DIM))
model.add(SimpleRNN(EMBEDDING_DIM, return_sequences=True))
model.add(SimpleRNN(64, return_sequences=False))
model.add(Dense(1))

model.build(input_shape=(None, None))
model.summary()










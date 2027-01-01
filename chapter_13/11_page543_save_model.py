import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

iris, iris_info = tfds.load("iris", with_info=True)
# print(iris_info)


tf.random.set_seed(1)
ds_orig = iris['image500']
ds_orig = ds_orig.shuffle(150, reshuffle_each_iteration=False)


ds_train_orig = ds_orig.take(100)
ds_test = ds_orig.skip(100)


ds_train = ds_train_orig.map(
    lambda x: (x['features'], x['label'])
)
ds_test = ds_test.map(
    lambda x: (x['features'], x['label'])
)



iris_model = tf.keras.Sequential([
    tf.keras.layers.Dense(16, activation='sigmoid',
                          name='fc1', input_shape=(4,)),
    tf.keras.layers.Dense(3, name='fc2',
                          activation='softmax')
])

# iris_model.build(input_shape=(None, 4)) #не надо так как в определении уже написано сколько input_shape(см. код выше)
print(iris_model.summary())

iris_model.compile(optimizer='adam',
                   loss='sparse_categorical_crossentropy',
                   metrics=['accuracy'])


num_epochs = 100
training_size = 100
batch_size = 2
steps_per_epoch = int(np.ceil(training_size / batch_size))
ds_train = ds_train.shuffle(buffer_size=training_size)
ds_train = ds_train.repeat()
ds_train = ds_train.batch(batch_size=batch_size)
ds_train = ds_train.prefetch(buffer_size=1000)

history = iris_model.fit(ds_train, epochs=num_epochs,
                         steps_per_epoch=steps_per_epoch,
                         verbose=2)

results = iris_model.evaluate(ds_test.batch(50), verbose=0)
print("iris_model result is:::: test loss: {:.4f}   test accuracy: {:.4f}".format(*results))






#сохранить и архитектуру и веса
iris_model.save("model_save/9_model/iris-classifier.h5",
                overwrite=True,
                include_optimizer=True
                # ,save_format='h5'
                )


#сохранить только архитектуру
json_string = iris_model.to_json()
with open("model_save/9_model/iris-classifier-architecture.json", "w") as json_file:
    json_file.write(json_string)

#сохранить только веса
iris_model.save_weights("model_save/9_model/iris-classifier-.weights.h5")



#load save model
iris_model_new = tf.keras.models.load_model(
    "model_save/9_model/iris-classifier.h5"
)
# print(iris_model_new.summary())
results = iris_model_new.evaluate(ds_test.batch(50), verbose=0)
print("iris_model_new result is:::: test loss: {:.4f}   test accuracy: {:.4f}".format(*results))







# вот как прочиtать архитектуру
with open("model_save/9_model/iris-classifier-architecture.json", "r") as json_file:
    json_string = json_file.read()
loaded_model = tf.keras.models.model_from_json(json_string)
# print(loaded_model.summary())

results = loaded_model.evaluate(ds_test.batch(50), verbose=0)
print("loaded_model_architecture result is:::: test loss: {:.4f}   test accuracy: {:.4f}".format(*results))













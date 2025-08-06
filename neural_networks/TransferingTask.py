

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras import layers 
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import  confusion_matrix, classification_report
# Load the MNIST dataset
mnist = keras.datasets.mnist.load_data()

(x_train, y_train), (x_test, y_test) = mnist

       



#https://www.tensorflow.org/api_docs/python/tf/keras/utils/to_categorical
y_train = keras.utils.to_categorical(y_train, num_classes=10)
y_test = keras.utils.to_categorical(y_test, num_classes=10)




#https://stackoverflow.com/questions/66924232/reshaping-mnist-for-resnet50
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

x_train = np.repeat(x_train, 3, axis=-1)
x_test = np.repeat(x_test, 3, axis=-1)

x_train = tf.image.resize(x_train, [32,32]) 
x_test = tf.image.resize(x_test, [32,32]) 

x_train = x_train.numpy()
x_test = x_test.numpy()



x_train = x_train /255
x_test = x_test /255

#Not written on my own. Adjusted code from Cell 11 in https://www.kaggle.com/code/socathie/mnist-w-resnet-and-data-augmentation?scriptVersionId=39499579&cellId=11
gen = ImageDataGenerator(rotation_range=0.1, width_shift_range=0.1, height_shift_range=0.1, 
                         shear_range=0.1, validation_split=0.2)
train_gen = gen.flow(x_train, y_train, subset="training", batch_size=32)
val_gen = gen.flow(x_train, y_train, subset="validation", batch_size=128)


# Build a CNN model
model = keras.applications.ResNet50(weights='imagenet',
                                             include_top = False, 
                                             input_shape = (32,32,3))

#https://stackoverflow.com/questions/60361070/how-to-freeze-specifics-layer-or-stage-in-resnet50
for layer in model.layers:
  layer.trainable = False

#https://stackoverflow.com/questions/66924232/reshaping-mnist-for-resnet50
#Uses GlobalMaxPooling2D like in source above
output = keras.layers.GlobalMaxPooling2D()(model.output)
output = keras.layers.Dense(10, activation='softmax')(output)

model = keras.Model(model.input, output)

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.fit(train_gen, epochs=5, validation_data=val_gen)

test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {test_acc:.4f}")

predictions = model.predict(x_test)


decodedPredictions = []
decoded_y_test = []

for label in predictions: 
    decodedPredictions.append(np.argmax(label))

for label in y_test: 
    decoded_y_test.append(np.argmax(label))

confusionMatrix = confusion_matrix(decoded_y_test, decodedPredictions)
print("\nConfusion Matrix:\n", confusionMatrix)

classificationReport = classification_report(decoded_y_test, decodedPredictions)
print("\nClassification Report:\n", classificationReport)

# In[ ]:





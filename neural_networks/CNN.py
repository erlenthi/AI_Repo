

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras import layers 
from sklearn.metrics import  confusion_matrix

# Load the MNIST dataset
mnist = keras.datasets.mnist.load_data()


(x_train, y_train), (x_test, y_test) = mnist


for i in range(235, 239): 
    plt.imshow(x_test[i], cmap='gray')
    plt.show()
    
print(x_train.max())
x_train = x_train /255
x_test = x_test /255
print(x_train.max())

#https://www.tensorflow.org/api_docs/python/tf/keras/utils/to_categorical
y_train = keras.utils.to_categorical(y_train, num_classes=10)
y_test = keras.utils.to_categorical(y_test, num_classes=10)



# Reshape data to add channel dimension (CNN expects 3D images)
x_train = x_train.reshape(-1, 28, 28, 1) 
x_test = x_test.reshape(-1, 28, 28, 1) 

# Build a CNN model
model = keras.Sequential([
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),  
    keras.layers.MaxPooling2D(2, 2), 
    keras.layers.Conv2D(64, (3, 3), activation='relu'), 
    keras.layers.MaxPooling2D(2, 2), 
    keras.layers.Flatten(), 
    keras.layers.Dense(128, activation='relu'), 
    keras.layers.Dense(10, activation='softmax')  
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])


model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

# Evaluate on the test set
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {test_acc:.4f}")

# Make predictions
predictions = model.predict(x_test)



index = 0
plt.imshow(x_test[index].reshape(28, 28), cmap='gray')
plt.title(f"Predicted: {np.argmax(predictions[index])}, Actual: {np.argmax(y_test[index])}")
plt.show()

decodedPredictions = []
decoded_y_test = []

for label in predictions: 
    decodedPredictions.append(np.argmax(label))

for label in y_test: 
    decoded_y_test.append(np.argmax(label))

confusionMatrix = confusion_matrix(decoded_y_test, decodedPredictions)
print("\nConfusion Matrix:\n", confusionMatrix)




# Load the MNIST dataset
mnist = keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values (scale between 0 and 1)
x_train, x_test = x_train / 255.0, x_test / 255.0


y_train = keras.utils.to_categorical(y_train, num_classes=10)
y_test = keras.utils.to_categorical(y_test, num_classes=10)


model2 = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)), 
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(10, activation='softmax')  
])

model2.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])


model2.fit(x_train, y_train, epochs=5)


# Make predictions
predictions = model2.predict(x_test)

# Evaluate on the test set
test_loss, test_acc = model2.evaluate(x_test, y_test)
print(f"Test Accuracy: {test_acc:.4f}")




decodedPredictions = []
decoded_y_test = []
for label in predictions: 
    decodedPredictions.append(np.argmax(label))

for label in y_test: 
    decoded_y_test.append(np.argmax(label))


confusionMatrix = confusion_matrix(decoded_y_test, decodedPredictions)
print("\nConfusion Matrix:\n", confusionMatrix)





# In[ ]:





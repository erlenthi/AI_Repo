import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras import layers 
import os 
import cv2 
import xml.etree.ElementTree as ET
from sklearn.model_selection import train_test_split 
from keras import Input, Model 


pictureFolderPath = "VOC2012_train_val/VOC2012_train_val/JPEGImages/"
annotationFolderPath = "VOC2012_train_val/VOC2012_train_val/annotations"

dir_list = os.listdir(annotationFolderPath)

pictureNames = []
labels = [] 
boundingboxes = []

for file in dir_list: 

    tree = ET.parse(annotationFolderPath + "/" + file)
    root = tree.getroot()
    
    size = root.find("size")
    width = float(size.find("width").text)
    height = float(size.find("height").text)

    pictureLabels = []
    pictureBoundingBoxes = []
    
    i = 0
    for objects in root.findall("object"):
        if objects.find("name").text == "dog" or objects.find("name").text == "person" or objects.find("name").text == "car":
            i = i + 1
            if i < 4: 
                boundingbox = objects.find("bndbox")
                x_max = float(boundingbox.find("xmax").text)/width
                y_min = float(boundingbox.find("ymin").text)/height
                y_max = float(boundingbox.find("ymax").text)/height
                x_min = float(boundingbox.find("xmin").text)/width 
                pictureBoundingBoxes.append(x_min)
                pictureBoundingBoxes.append(y_min)
                pictureBoundingBoxes.append(x_max)
                pictureBoundingBoxes.append(y_max)

                if objects.find("name").text == "dog":
                    pictureLabels.append([1,0,0]) 
                if objects.find("name").text == "person":
                    pictureLabels.append([0,0,1])
                if objects.find("name").text == "car":
                    pictureLabels.append([0,1,0])     
            else: 
                break 
    if i == 4: 
        pictureNames.append(root.find("filename").text)
        labels.append(pictureLabels)
        boundingboxes.append(pictureBoundingBoxes)

x = []

for pictureName in pictureNames: 
    picture = cv2.imread(pictureFolderPath + pictureName)
    picture = cv2.resize(picture, (224, 224))
   
    picture = picture / 255.0  
    x.append(picture)


x = np.array(x)
boundingboxes = np.array(boundingboxes)
labels = np.array(labels)

print(labels)
print(boundingboxes)

X_train, X_test, y_train_bounding_boxes, y_test_bounding_boxes, y_train_labels, y_test_labels, = train_test_split(x,  boundingboxes, labels, test_size=0.2, random_state=42)

y_test_bounding_boxes = np.array(y_test_bounding_boxes)
y_train_bounding_boxes = np.array(y_train_bounding_boxes)

y_test_labels = np.array(y_test_labels)
y_train_labels = np.array(y_train_labels)


print("X_train:", type(X_train), X_train.shape)
print("y_train_bounding_boxes:", type(y_train_bounding_boxes), y_train_bounding_boxes.shape)
print("y_train_labels:", type(y_train_labels), y_train_labels.shape)

print("X_test:", type(X_test), X_test.shape)
print("y_test_bounding_boxes:", type(y_test_bounding_boxes), y_test_bounding_boxes.shape)
print("y_test_labels:", type(y_test_labels), y_test_labels.shape)



# Build a CNN model
#earned multiple output from https://stackoverflow.com/questions/44036971/multiple-outputs-in-keras
inputs = Input(shape=(224, 224, 3), name='input')
x = keras.layers.Conv2D(32, (3, 3), activation='relu')(inputs) # Conv layer 1
x = keras.layers.MaxPooling2D(2, 2)(x)
x = keras.layers.Conv2D(64, (3, 3), activation='relu')(x)
x = keras.layers.MaxPooling2D(2, 2)(x)
x= keras.layers.Flatten()(x)
x = keras.layers.Dense(128, activation='relu')(x)
boundingBoxOutput = keras.layers.Dense(12, activation="sigmoid", name="boundingBoxOutput")(x)
labelOutput = keras.layers.Dense(9, activation='softmax')(x)
    #Reshape because of error 
    #https://keras.io/api/layers/reshaping_layers/reshape/
    #https://github.com/keras-team/keras/issues/2713
labelOutput = keras.layers.Reshape((3, 3), name="labelOutput")(labelOutput)

model = Model(inputs=inputs, outputs=[boundingBoxOutput, labelOutput])
#Learned multiple output from
#https://medium.com/data-science/building-a-multi-output-convolutional-neural-network-with-keras-ed24c7bc1178
# Compile the model
model.compile(optimizer='adam',
              loss={'boundingBoxOutput':'mse',
                    'labelOutput':'categorical_crossentropy'},
              metrics={'boundingBoxOutput':'mae',
                       'labelOutput':'accuracy'})

# Train the model
#https://stackoverflow.com/questions/66785014/how-to-plot-the-accuracy-and-and-loss-from-this-keras-cnn-model
#https://stackoverflow.com/a/78078735
history = model.fit(X_train, {'boundingBoxOutput': y_train_bounding_boxes, 'labelOutput': y_train_labels}, 
                    epochs=5, validation_data=(X_test, {'boundingBoxOutput': y_test_bounding_boxes, 'labelOutput': y_test_labels}))

plt.plot(history.history['loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['Loss'], loc='upper left')
plt.show()

predictions = model.predict(X_test)
numberOfBoxes = 3
def visualizeObjectDetection(picture, boundingBoxList, labelList): 
    boundingBoxes = boundingBoxList * 224
    firstIndex = 0
    for objectNumber in range(0,numberOfBoxes): 
        #Hardcoding label text conversion
        labelText = "" 
        label = labelList[objectNumber]
        if label[0] == max(label): labelText = "dog"
        if label[1] == max(label): labelText = "car"
        if label[2] == max(label): labelText = "person"
        cv2.putText(picture,labelText,(int(boundingBoxes[firstIndex]), int(boundingBoxes[firstIndex+1]-10)),0,0.3,(255,0,0))
        cv2.rectangle(picture, (int(boundingBoxes[firstIndex]), int(boundingBoxes[firstIndex+1])), (int(boundingBoxes[firstIndex+2]), int(boundingBoxes[firstIndex+3])), (255, 0, 0), 2)
        firstIndex = firstIndex + 4
    cv2.imshow("Predictions", picture)
    cv2.waitKey() 
i = 0
for boundingBoxes in predictions[0]: 
    picture = X_test[i]
    picture = (picture*255).astype(np.uint8)
    cv2.resize(picture, (500,500))
    visualizeObjectDetection(picture, predictions[0][i], predictions[1][i])
    #Removing the drawn predicted boxes and labels
    picture = X_test[i]
    picture = (picture*255).astype(np.uint8)
    visualizeObjectDetection(picture, y_test_bounding_boxes[i], y_test_labels[i])
    i = i+1



#History, Layer Names, Multiple Outputs 
#https://medium.com/data-science/building-a-multi-output-convolutional-neural-network-with-keras-ed24c7bc1178



#https://stackoverflow.com/questions/60955014/how-can-i-create-a-label-encoder-utilizing-only-numpy-and-not-sklearn-labelenco



#Sigmoid in output layer
#https://datascience.stackexchange.com/questions/129106/how-to-chose-the-right-activation-function-for-cnn-output-depending-on-the-outpu
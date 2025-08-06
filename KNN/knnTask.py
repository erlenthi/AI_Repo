from sklearn.neighbors import KNeighborsClassifier 
import pandas as pd
from sklearn.model_selection import train_test_split 
from sklearn.metrics import  confusion_matrix, classification_report
from PIL import Image
import numpy as np 


data = pd.read_csv('mnist_test.csv') 

#https://stackoverflow.com/questions/19143667/how-to-read-a-csv-without-the-first-column 
X = data.drop(data.columns[0], axis=1)
y = data['label']  

print(X.shape)
print(data.info)


#https://how.dev/answers/convert-a-pil-image-to-numpy-array

#https://stackoverflow.com/questions/12201577/how-can-i-convert-an-rgb-image-into-grayscale-in-python
img = Image.open("knn_test.png").convert("L")
numpy_array = np.array(img)
#https://stackoverflow.com/questions/59402986/if-image-has-shape-28-28-3-1-how-do-i-convert-it-to-shape-28-28-3 
numpy_array = np.reshape(img, (28*28))


print(numpy_array.shape)





X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

knn = KNeighborsClassifier(n_neighbors=4)

knn.fit(X_train,y_train)

#https://stackoverflow.com/questions/69326639/sklearn-warning-valid-feature-names-in-version-1-0
#knn.fit(X_train.values,y_train.values)



#print(X_train)

y_pred = knn.predict(X_test)


conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", conf_matrix)



class_report = classification_report(y_test, y_pred)
print("\nClassification Report:\n", class_report)


#[[0.  0.  0.  0.7 0.  0.3 0.  0.  0.  0. ]] probably means 70% chance of 3, which is the correct one
y_pred2 = knn.predict_proba(numpy_array.reshape(1,-1))

print(y_pred2) 
#The KNN model takes the 28x28 pixels from the image and compares it to the data in the training set. Since K = 10 and X_train = 8000 and y_pred2 = [[0.  0.  0.  0.7 0.  0.3 0.  0.  0.  0. ]], that means that out of the 8000 images, 7 of the "closest" images are 3 and 3 of them are 4. The closest image is found using a similiarty metric and no weight is given  


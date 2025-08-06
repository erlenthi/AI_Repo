import pandas as pd 
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split
from sklearn.metrics import  confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler


#	Load dataset 
data = pd.read_csv('apple_quality.csv')

print(data)


data['Quality'] = preprocessing.LabelEncoder().fit_transform(data['Quality'])

print(data)

X = data[['Size', 'Weight', 'Sweetness', 'Crunchiness', 'Juiciness', 'Ripeness', 'Acidity']]   # Features
y = data['Quality']  #  (1 or  0)

scaler = StandardScaler()
scaled = scaler.fit_transform(X)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(scaled, y, test_size=0.2, random_state=42)

model = LogisticRegression().fit(X_train, y_train)

y_pred = model.predict(X_test) 

#Using confusion matrix and classification report like in lab 4
conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", conf_matrix)

class_report = classification_report(y_test, y_pred)
print("\nClassification Report:\n", class_report)

print(y.size)

print(1-(99/300))



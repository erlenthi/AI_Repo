import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

data = pd.read_csv('mushroom_cleaned.csv') 



data = pd.get_dummies(data, columns=['cap-shape', 'gill-attachment','gill-color', 'season','stem-color'])

print(data.describe) 


#	Check for missing values like in Lab2 task 2 
if data.isnull().sum().any():
    print("Dataset contains missing values.") 
else:
    print("No missing values in the dataset.")


X = data.drop(columns=['class']) # Features
y = data['class']

print(X.head()) 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Standardize features like in lab 3
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Trainning Svm like in lab 4
svm_model = SVC(kernel='poly')
svm_model.fit(X_train, y_train)

y_pred = svm_model.predict(X_test)

conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", conf_matrix)

# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')
class_report = classification_report(y_test, y_pred)

# Print results
print(f"Acxuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")
print("\nClassification Report:\n", class_report)
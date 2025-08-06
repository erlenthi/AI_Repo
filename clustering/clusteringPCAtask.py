#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd 
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import seaborn as sns 
from sklearn import preprocessing
from sklearn.decomposition  import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import  confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression 

data = pd.read_csv('apple_quality.csv') 

print(data)

data['Quality'] = preprocessing.LabelEncoder().fit_transform(data['Quality'])

data = data.drop(columns='A_id')
df = data.drop(columns=['Quality']) 

scaler = StandardScaler()
scaled = scaler.fit_transform(df)



pca = PCA(n_components=6)  
principal_components = pca.fit_transform(scaled)

print(pca.explained_variance_ratio_)

for i in range(2,7): 
    pca = PCA(n_components=i)  
    principal_components = pca.fit_transform(scaled)
    explained_variance_ratio_sum = pca.explained_variance_ratio_.sum()
    print(explained_variance_ratio_sum)
    




pca = PCA(n_components=6) 
principal_components = pca.fit_transform(scaled)
plt.plot(range(1,7), pca.explained_variance_ratio_, marker='o')
plt.title('Explained Variance Ratio for number of components')
plt.ylabel('Explained Variance Ratio')
plt.xlabel('Number of component')
plt.show()

pca_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2','PC3','PC4','PC5','PC6'])
pca_df['Quality'] = data['Quality']


#Compare the reduced feature set with the original dataset. 
print(data)
print(pca_df) 


#Create a 2D scatter plot of the transformed data using the first two principal components. 


print("Max")
print(pca_df.var())
print(data.max())
print("Min")
print(pca_df.min())
print(data.min())


X_train, X_test, y_train, y_test = train_test_split(pca_df[['PC1', 'PC2','PC3','PC4','PC5','PC6']], pca_df['Quality'], test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)

X_train2, X_test2, y_train2, y_test2 = train_test_split(scaled, pca_df['Quality'], test_size=0.2, random_state=42)
model2 = LogisticRegression().fit(X_train2, y_train2)

y_pred = model.predict(X_test) 
conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", conf_matrix)
class_report = classification_report(y_test, y_pred)
print("\nClassification Report:\n", class_report)

y_pred2 = model2.predict(X_test2) 
conf_matrix2 = confusion_matrix(y_test2, y_pred2)
print("\nConfusion Matrix 2:\n", conf_matrix2)
class_report2 = classification_report(y_test2, y_pred2)
print("\nClassification Report 2:\n", class_report2)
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


data = pd.read_csv('apple_quality.csv') 

print(data)

data['Quality'] = preprocessing.LabelEncoder().fit_transform(data['Quality'])


df = data.drop(columns=['Quality','A_id']) 
print(df)

scaler = StandardScaler()
scaled = scaler.fit_transform(df)



#################################################################################Elbow combination of lecture 6 and https://medium.com/@nitin.data1997/the-magic-of-k-means-clustering-a-comprehensive-exploration-with-penguins-75d299b388d7 


WCSS = []

for i in range(1,20): 
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(scaled)
    WCSS.append(kmeans.inertia_)

plt.plot(range(1,20), WCSS, marker='o')
plt.title('Elbow Curve')
plt.xlabel('K - Value')
plt.ylabel('WCSS')

plt.show()


#####################################################################################Elbow and pairplot from https://medium.com/@nitin.data1997/the-magic-of-k-means-clustering-a-comprehensive-exploration-with-penguins-75d299b388d7 




#K-means from lab 6 
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans.fit(scaled)
labels = kmeans.labels_

scaled_df = pd.DataFrame(scaled, columns = df.columns)
scaled_df['Label'] = labels 
sns.pairplot(scaled_df, hue='Label', palette='viridis')
plt.show()




#Scaled data to dataframe
#https://stackoverflow.com/questions/35723472/how-to-use-sklearn-fit-transform-with-pandas-and-return-dataframe-instead-of-num/35724176

#K-means 
from sklearn.metrics import  confusion_matrix, classification_report


#Showing the correlation between the K-means and the quality
print(confusion_matrix(labels, data['Quality']))


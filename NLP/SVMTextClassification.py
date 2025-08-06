
#!/usr/bin/env python
# coding: utf-8

# In[5]:


# In[9]:


import nltk
import numpy as np
import string 
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

#Debugging error message told me to use punkt_tab and it worked
nltk.data.path.append("c:\\Users\\erlen\\AppData\\Local\\Programs\\Python\\Python311\\nltk_data")  
nltk.download('punkt_tab', force=True)
nltk.download('stopwords' )

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
stop_words = set(stopwords.words("english"))

# In[27]:


import spacy

from sklearn.datasets import fetch_20newsgroups
data = fetch_20newsgroups(subset='train', remove=('headers','footers','quotes'))
documents = data.data
#Learned data.target_names from official sklearn documentation https://scikit-learn.org/0.19/datasets/twenty_newsgroups.html
print("Label names: ", data.target_names)
labels = data.target
print("Labels: ", labels)
print("Number of labels: ", len(labels))
print("Number of documents", len(documents))
print("First document: ", documents[0])
print("Last document: ", documents[len(documents)-1])

print("Label: ", data.target_names[19])


# Load English NLP model
nlp = spacy.load("en_core_web_sm")

for i in range(3): 
    print ("\n Document at index: ", i, " Label: ", data.target_names[labels[i]], "\n Text: ", documents[i])

#https://www.nltk.org/api/nltk.tokenize.word_tokenize.html
# Removing Stopwords NLTK https://www.kaggle.com/code/harikajds/nltk-stopwords
from nltk.stem import * 
from nltk.stem.porter import * 
def nltk_preprocessing(document): 
    
    nltk_tokens = word_tokenize(document.lower())
    
    filtered_tokens_nltk = []
    for token in nltk_tokens: 
        if token not in stop_words and token not in string.punctuation: 
            filtered_tokens_nltk.append(token)

    return filtered_tokens_nltk


allDocuments = []
i = 0 
for document in documents: 
    allDocuments.append(' '.join(nltk_preprocessing(document)))
tfidf = TfidfVectorizer() 
tfidf_matrix = tfidf.fit_transform(allDocuments)


X_train, X_test, y_train, y_test = train_test_split(tfidf_matrix, labels, test_size=0.2, random_state=42)

#Using class_weight learnt from the official documentation: https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html


#svm_model = LinearSVC(class_weight="balanced")
svm_model = LinearSVC()
svm_model.fit(X_train, y_train)

y_pred = svm_model.predict(X_test)


conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", conf_matrix)

class_report = classification_report(y_test, y_pred)
print("\nClassification Report:\n", class_report)

print("Label: ", data.target_names[7])

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy: ", accuracy)

#Suggest one or two ways to improve classification: 
# Currently there are less of some labels than others. That can be fixed with weighs
#Maybe standardscaler?
#Maybe another kernel? 
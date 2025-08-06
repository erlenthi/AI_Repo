#!/usr/bin/env python
# coding: utf-8

# In[5]:


# In[9]:


import nltk
import numpy as np
from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split
from sklearn.metrics import  confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score



from sklearn.datasets import fetch_20newsgroups
data = fetch_20newsgroups(subset='train', remove=('headers','footers','quotes'))
documents = data.data
labels = data.target

i = 0
for document in documents[:3]: 
   i = i+1
   print("\n Document number ", i, ": ", document)
   
#Debugging error message told me to use punkt_tab and it worked
nltk.data.path.append("c:\\Users\\erlen\\AppData\\Local\\Programs\\Python\\Python311\\nltk_data")  
nltk.download('punkt_tab', force=True)
nltk.download('stopwords' )

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
stop_words = set(stopwords.words("english"))
import spacy
# Load English NLP model
nlp = spacy.load("en_core_web_sm")
stop_words = set(stopwords.words('english'))  # Load stopwords


from nltk.stem import * 
from nltk.stem.porter import * 
import string 

from sklearn.feature_extraction.text import TfidfVectorizer
import string 
def nltk_preprocessing(document): 

    nltk_tokens = word_tokenize(document.lower())
    #stopword removal from lab 10, but without alphanumeric filtering: 
    filtered_tokens = [word for word in nltk_tokens if word not in stop_words and word not in string.punctuation]

    

    
#and token not in [',','.']
    #Porter Stemmer
    #https://www.nltk.org/howto/stem.html
    stemmer = PorterStemmer()
    stemmed_words = [stemmer.stem(filtered_token) for filtered_token in filtered_tokens]
    print("Without Stopwords and Stemmed NLTK:", stemmed_words)
    return stemmed_words


def spacy_preprocessing(document): 
    #https://www.nltk.org/api/nltk.tokenize.word_tokenize.html
    # Process the text with spaCy
    doc = nlp(document)
    
    # Lemmatization 
    lemmas = [token.lemma_.lower() for token in doc if not token.is_stop and not token == "\n" and token.is_alpha]
    print("Lemmatized Words:", lemmas)

    return lemmas


        
allDocuments = []

for document in documents: 
   allDocuments.append(' '.join(nltk_preprocessing(document)))

tfidf = TfidfVectorizer() 

tfidf_matrix = tfidf.fit_transform(allDocuments)

X_train, X_test, y_train, y_test = train_test_split(tfidf_matrix , labels, test_size=0.2, random_state=42)

#X_train_tf_idf = tfidf.fit_transform(X_train)
#X_test_tf_idf = tfidf.fit_transform(X_test)


model = LogisticRegression().fit(X_train, y_train)

y_pred = model.predict(X_test)                                        

class_report = classification_report(y_test, y_pred)
print("\nClassification Report:\n", class_report)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy: ", accuracy)


i = 0
TF_IDF_score_sums = []
numberInCategory = 0
firstRow = True 
categoryNumber = 10
for row in tfidf_matrix: 
    #Learned about toarray() from https://github.com/scipy/scipy/issues/14131 
    if labels[i] == categoryNumber:
      j = 0 
      numberInCategory = numberInCategory+1
      for word_score in row.toarray()[0]: 
         if(firstRow): 
            TF_IDF_score_sums.append(word_score)
         else: 
            TF_IDF_score_sums[j] = TF_IDF_score_sums[j] + word_score 
            j = j + 1
      firstRow = False 
    i = i + 1     
#https://codesignal.com/learn/courses/introduction-to-tf-idf-vectorization-in-python/lessons/transforming-text-into-insights-an-introduction-to-tf-idf-vectorization-in-python?identifier=2258
names = tfidf.get_feature_names_out()


import matplotlib.pyplot as plt

names_list = []
score_sums_list = []

i = 0
#Got the idea to use argsort from "https://github.com/scikit-learn/scikit-learn/issues/8265#issuecomment-590906287"
sorted_scores = np.argsort(TF_IDF_score_sums)
for index in np.flip(sorted_scores)[:10]: 
      names_list.append(names[index])
      score_sums_list.append((TF_IDF_score_sums)[index])
      plt.show()
      print("Ranking: ", i , "\n Word: ", names[index],"\n Sum of TF-IDF: " ,
            (TF_IDF_score_sums)[index], "\n Average TF-IDF: ",((TF_IDF_score_sums)[index]/numberInCategory))
      i = i+1

plt.bar(names_list, score_sums_list)
plt.show()















###############################################

#https://www.nltk.org/api/nltk.tokenize.word_tokenize.html
nltk_tokens = word_tokenize(documents[0].lower())


print("NLTK Tokens:", nltk_tokens)

print("NLTK Tokens length:", len(nltk_tokens))

    # Removing Stopwords NLTK https://www.kaggle.com/code/harikajds/nltk-stopwords
filtered_tokens_nltk = []
for token in nltk_tokens: 
   if token not in stop_words: 
      filtered_tokens_nltk.append(token)
print("Without Stopwords NLTK:", filtered_tokens_nltk)

    #Porter Stemmer
    #https://www.nltk.org/howto/stem.html
stemmer = PorterStemmer()
stemmed_words = [stemmer.stem(filtered_token) for filtered_token in filtered_tokens_nltk]
print("Without Stopwords and Stemmed NLTK:", stemmed_words)

tfidf = TfidfVectorizer() 

tfidf_matrix = tfidf.fit_transform([' '.join(stemmed_words)])
#https://codesignal.com/learn/courses/introduction-to-tf-idf-vectorization-in-python/lessons/transforming-text-into-insights-an-introduction-to-tf-idf-vectorization-in-python?identifier=2258
names = tfidf.get_feature_names_out()

row = tfidf_matrix[0]
i = 0
  #Learned about toarray() from https://github.com/scipy/scipy/issues/14131 
for word_score in row.toarray()[0]: 
    print("\n Word: ", names[i], "Score: ", word_score)
    i = i+1




# Named Entity Recognition (NER)
entities = [(ent.text, ent.label_) for ent in doc.ents]
print("Named Entities:", entities)







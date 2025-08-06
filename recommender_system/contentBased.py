from sklearn.feature_extraction.text import TfidfVectorizer

import pandas as pd
#!/usr/bin/env python
# coding: utf-8

# In[5]:


# In[9]:


import numpy as np
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
stop_words = set(stopwords.words("english"))
from sklearn.preprocessing import StandardScaler
from nltk.stem import * 
from nltk.stem.porter import * 
import keras 
from keras import layers
from sklearn.model_selection import train_test_split 


url = "https://files.grouplens.org/datasets/movielens/ml-100k/u.data" 

df = pd.read_csv(url, sep="\t", names=["user_id", "item_id", "rating", "timestamp"]) 


movies = pd.read_csv("https://files.grouplens.org/datasets/movielens/ml-100k/u.item", sep="|", encoding="latin-1", header=None, names=[

"movie_id", "title", "release_date", "video_release_date", "IMDb_URL",

"unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",

"Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",

"Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"

])

genres = movies[["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",

"Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",

"Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]]



#https://pandas.pydata.org/docs/reference/api/pandas.merge.html
df2 = pd.merge(df, movies, left_on="item_id", right_on="movie_id")


genresList = ["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",

"Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",

"Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]

genresListX = []
for genre in genresList: 
    genresListX.append(genre + "_x")

genresListY = []
for genre in genresList: 
    genresListY.append(genre + "_y")

df2_train, df2_test = train_test_split(df2,  test_size = 0.2, random_state=42)

df3_train = df2_train.copy()

#Learnt how to use case_when correctly from the link below
#https://stackoverflow.com/questions/49228596/pandas-case-when-default-in-pandas
for genre in genresList: 
    df3_train[genre] = df3_train[genre].case_when([(df3_train[genre] == 1, df3_train["rating"])])

df3_category_sums = df3_train.groupby("user_id")[genresList].sum()

print(df3_category_sums)

#Learned normalization per row from link below
#https://en.moonbooks.org/Articles/How-to-normalize-each-row-of-an-Pandas-DataFrame-into-percentages-/
user_genre_scores_norm = df3_category_sums.div(df3_category_sums.sum(axis=1), axis=0)


test_df_with_training_vectors = pd.merge(user_genre_scores_norm, df2_test, on="user_id")
training_df_with_training_vectors =  pd.merge(user_genre_scores_norm, df2_train, on="user_id")

print(training_df_with_training_vectors)


X_train_movies = training_df_with_training_vectors[genresListY]
X_train_users = training_df_with_training_vectors[genresListX]

X_test_movies = test_df_with_training_vectors[genresListY]
X_test_users = test_df_with_training_vectors[genresListX]

print(X_train_movies)
print(X_test_movies)

y_train = np.array((training_df_with_training_vectors["rating"]).values)
y_test = np.array((test_df_with_training_vectors["rating"]).values)

scaler = StandardScaler()

y_train = scaler.fit_transform(y_train.reshape(-1,1))
y_test = scaler.transform(y_test.reshape(-1,1))

user_preferences_input = keras.Input(shape=(19,), name="userInput")
movie_genre_input = keras.Input(shape=(19,), name="genreInput")

merged_vectors = layers.Concatenate()([user_preferences_input, movie_genre_input])

dense_layer = keras.layers.Dense(50, activation='relu')(merged_vectors)
#Linear output layer
output = keras.layers.Dense(1, name = "output")(dense_layer)

model = keras.Model(inputs=[user_preferences_input,movie_genre_input], outputs=output)

model.compile(optimizer='adam',
              loss={'output':'mse'},
              metrics={'output':'mae'})

X_test_users_split = np.array_split(X_test_users, 2)
y_test_split = np.array_split(y_test, 2)
X_test_movies_split = np.array_split(X_test_movies, 2)

history = model.fit({'userInput': X_train_users, "genreInput": X_train_movies}, 
    y_train, epochs=5, 
    validation_data=({'userInput': X_test_users_split[0], 'genreInput': X_test_movies_split[0]}, y_test_split[0])
    )

from sklearn.metrics import root_mean_squared_error

#https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html
y_pred = model.predict({'userInput': X_test_users_split[1], "genreInput": X_test_movies_split[1]})

print("Content-based filtering RMSE: ", root_mean_squared_error(y_test_split[1], y_pred))

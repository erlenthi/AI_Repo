import pandas as pd
#!/usr/bin/env python
# coding: utf-8

# In[5]:


# In[9]:


import numpy 
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
stop_words = set(stopwords.words("english"))
from sklearn.preprocessing import StandardScaler
from nltk.stem import * 
from nltk.stem.porter import * 
import keras 
from keras import layers
from sklearn.model_selection import train_test_split 


from sklearn.feature_extraction.text import TfidfVectorizer


url = "https://files.grouplens.org/datasets/movielens/ml-100k/u.data" 

df = pd.read_csv(url, sep="\t", names=["user_id", "item_id", "rating", "timestamp"]) 



print(df["rating"])

print(df.sort_values(by="user_id"))

print("Number of unique users : " ,len(df["user_id"].unique()))

print("Number of unique movies: " ,len(df["item_id"].unique()))


movies = pd.read_csv("https://files.grouplens.org/datasets/movielens/ml-100k/u.item", sep="|", encoding="latin-1", header=None, names=[

"movie_id", "title", "release_date", "video_release_date", "IMDb_URL",

"unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",

"Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",

"Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"

])
#https://pandas.pydata.org/docs/reference/api/pandas.merge.html
ratings_and_metadata = pd.merge(movies,df, left_on='movie_id', right_on = 'item_id')




#df["rating"] = df["rating"].values.astype(numpy.float16)

#https://www.statology.org/pandas-pivot-table-replace-nan-with-0/
movie_ratings = df.pivot_table(index="user_id", columns="item_id", values="rating", fill_value = 0)



#Keras Model Design: https://www.kaggle.com/code/terminate9298/movie-recommendation-system-for-deployment?scriptVersionId=28048425&cellId=61

user_input = keras.Input(shape=(1,), name="userInput")
genre_input = keras.Input(shape=(19,), name="genreInput")

user_embedding = layers.Embedding(input_dim = len(df["user_id"].unique()) +1,output_dim=50, input_length=1)(user_input)
user_vector = layers.Flatten()(user_embedding)

merged_vectors = layers.Concatenate()([user_vector, genre_input])

dense_layer = keras.layers.Dense(50, activation='relu')(merged_vectors)
#Linear output layer
output = keras.layers.Dense(1, name = "output")(dense_layer)

model = keras.Model(inputs=[user_input,genre_input], outputs=output)
#print (X_scaled)

model.compile(optimizer='adam',
              loss={'output':'mse'},
              metrics={'output':'mae'})

genres = ratings_and_metadata[["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",

"Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",

"Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]]

X_genres = numpy.array(genres.values)
X_users = numpy.array(df["user_id"].values)


X_train_users, X_test_users, X_train_genres, X_test_genres, y_train, y_test = train_test_split(X_users, X_genres, numpy.array((df["rating"]).values) , test_size = 0.2, random_state=42)

scaler = StandardScaler()

y_train = scaler.fit_transform(y_train.reshape(-1,1))
y_test = scaler.transform(y_test.reshape(-1,1))


history = model.fit({'userInput': X_train_users, "genreInput": X_train_genres}, 
    y_train, epochs=5, 
    validation_data=({'userInput': X_test_users, 'genreInput': X_test_genres}, y_test)
    )

from sklearn.metrics import root_mean_squared_error

#https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html
y_pred = model.predict({'userInput': X_test_users, "genreInput": X_test_genres})
print("Content-based filtering RMSE: ", root_mean_squared_error(y_test, y_pred))


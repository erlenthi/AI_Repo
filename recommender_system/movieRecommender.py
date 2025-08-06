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


print(df)
print(df["rating"])


print("Unique: ", df["rating"].unique())
print("Mean: ", df["rating"].mean())
print("Max: ", df["rating"].max())
print("Min: ", df["rating"].min())

print("Number of unique users : " ,len(df["user_id"].unique()))

print("Number of unique movies: " ,len(df["item_id"].unique()))

if df.isnull().sum().any():
    print("Dataset contains missing values.") 
else:
    print("No missing values in the dataset.")

X_movies = numpy.array(df["item_id"].values)
X_users = numpy.array(df["user_id"].values)


X_train_users, X_test_users, X_train_movies, X_test_movies, y_train, y_test = train_test_split(X_users, X_movies, numpy.array((df["rating"]).values) , test_size = 0.2, random_state=42)

scaler = StandardScaler()

y_train = scaler.fit_transform(y_train.reshape(-1,1))
y_test = scaler.transform(y_test.reshape(-1,1))


movie_ratings = df.pivot_table(index="item_id", columns="user_id", 
                               values="rating")
print(movie_ratings)
last_movie_rating = 0
#Primitive collaborative filtering 
test_user_id = 1
for movie_id in range(1,6): 
    print("Actual rating: ", movie_ratings.at[movie_id,test_user_id])
    #saving the actual movie rating so it can be restored so that the testing of rating only removes one rating a time. 
    last_movie_rating = movie_ratings.at[movie_id,test_user_id]
    movie_ratings.at[movie_id,test_user_id] = numpy.nan

    correlations = movie_ratings.corr()[test_user_id].sort_values(ascending=False)

    for user_correlation_index in correlations.index: 
        similar_user_rating = movie_ratings.at[movie_id,user_correlation_index]
        if not numpy.isnan(similar_user_rating): 
          print("Predicted rating based on the most similar user: ", similar_user_rating, "similar user id: ", user_correlation_index )
          break
    movie_ratings.at[movie_id,test_user_id] = last_movie_rating




#Keras Model Design: https://www.kaggle.com/code/terminate9298/movie-recommendation-system-for-deployment?scriptVersionId=28048425&cellId=61

user_input = keras.Input(shape=(1,), name="userInput")
movie_input = keras.Input(shape=(1,), name="movieInput")

user_embedding = layers.Embedding(input_dim = len(df["user_id"].unique()) +1,output_dim=50, input_length=1)(user_input)
movie_embedding = layers.Embedding(input_dim = len(df["item_id"].unique()) +1,output_dim=50, input_length=1)(movie_input)

user_vector = layers.Flatten()(user_embedding)
movie_vector = layers.Flatten()(movie_embedding)

merged_vectors = layers.Concatenate()([user_vector, movie_vector])

dense_layer = keras.layers.Dense(50, activation='relu')(merged_vectors)
#Linear output layer
output = keras.layers.Dense(1, name = "output")(dense_layer)

model = keras.Model(inputs=[user_input,movie_input], outputs=output)

#from IPython.display import SVG 
#from tensorflow.keras.utils.vis_utils import model_to_dot 

#SVG(model_to_dot( model,  show_shapes=True, show_layer_names=True).create(prog='dot', format='svg'))
#print (X_scaled)

model.compile(optimizer='adam',
              loss={'output':'mse'},
              metrics={'output':'mae'})


#https://www.w3schools.com/python/numpy/numpy_array_split.asp
X_test_users_split = numpy.array_split(X_test_users, 2)
y_test_split = numpy.array_split(y_test, 2)
X_test_movies_split = numpy.array_split(X_test_movies, 2)


history = model.fit({'userInput': X_train_users, 
                     "movieInput": X_train_movies}, 
    y_train, epochs=5, 
    validation_data=({'userInput': X_test_users_split[0], 
                      'movieInput': X_test_movies_split[0]},y_test_split[0])
    )

from sklearn.metrics import root_mean_squared_error

y_pred = model.predict({'userInput': X_test_users_split[1], "movieInput": X_test_movies_split[1]})

predicted_scores = y_pred[:10]
actual_scores = y_test_split[1][:10]

unscaled_predicted_scores =  scaler.inverse_transform(predicted_scores)
unscaled_actual_scores = scaler.inverse_transform(actual_scores)

for index in range(10): 
    print("Predicted score for movie with id: ", X_test_movies_split[1][index], 
          " and user with id: ",X_test_users_split[1][index], 
          " : ", unscaled_predicted_scores[index],  "\n Actual Score: ", unscaled_actual_scores[index] )


averages = scaler.transform(numpy.full((1,len(y_test_split[1]) ),df["rating"].mean()).reshape(-1,1))

print(root_mean_squared_error(y_test_split[1], averages))

print(root_mean_squared_error(y_test_split[1], y_pred))



movies = pd.read_csv("https://files.grouplens.org/datasets/movielens/ml-100k/u.item", sep="|", encoding="latin-1", header=None, names=[

"movie_id", "title", "release_date", "video_release_date", "IMDb_URL",

"unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",

"Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",

"Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"

])


from sklearn.metrics.pairwise import linear_kernel

genres = movies[["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",

"Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",

"Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]]

#https://pandas.pydata.org/docs/reference/api/pandas.merge.html
#pd.merge(df, restaurant_review_frame, left_on='business_id', how='outer')





cosine_sim = linear_kernel(genres, genres)

indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()

title = "One Flew Over the Cuckoo's Nest (1975)"

 # Get the index of the movie that matches the title
idx = indices[title]

    # Get the pairwsie similarity scores of all movies with that movie
sim_scores =    sim_scores = cosine_sim[idx]

    # Sort the movies based on the similarity scores
top_sim_scores = numpy.flip(numpy.argsort(sim_scores))[:10]


print("Movies with genres similar to ", movies['title'].iloc[top_sim_scores])
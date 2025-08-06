import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
import time

# get the current time in seconds since the epoch
seconds = time.time()



# Output: Seconds since epoch = 1672214933.6804628
#	Load dataset 
data = pd.read_csv('Ice_cream-Sellingdata.csv')
#	ExpLoratory Data AnaLysis 

print(data)
print(data.describe())
#	Check for missing values

X = data[['Temperature (°C)']]  
y = data['Ice Cream Sales (units)']  


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

seconds2 = time.time()
print("Seconds since epoch =", seconds2 - seconds)	


polynominalDegree = 3

poly = PolynomialFeatures(degree=polynominalDegree) 
poly_X_train = poly.fit_transform(X_train)
poly_X_test = poly.fit_transform(X_test)


#	Train the modeL. From lab 2
model = LinearRegression() 
model.fit(poly_X_train, y_train) 
y_pred = model.predict(poly_X_test) 

mse = mean_squared_error(y_test, y_pred) 
r2 = r2_score(y_test, y_pred) 
mae = mean_absolute_error(y_test, y_pred)

print("MSE: ", mse)
print("R2 Score for value " , polynominalDegree, ": ", r2)
print("MAE: ", mae)



plt.scatter(X_test, y_test, color='blue')
plt.scatter(X_test, y_pred, color='red')
plt.xlabel("Temperature (°C)") 
plt.ylabel("Ice Cream Sales (units)") 
plt.title("Relationship between temperature and ice cream sales")
plt.show() 




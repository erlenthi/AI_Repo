import numpy as np 

X = np.array([1,3,5,7]) 
Y = np.array([30,50,70,90]) 

m = (np.mean(X * Y) - np.mean(X) * np.mean(Y)) / (np.mean(X**2) - np.mean(X)**2) 
c = np.mean(Y) - m * np.mean(X) 

def predict_score(hours): 
    return m * hours + c 

hours = float(input("Enter study hours: ")) 
print(f"AI Prediction: Your score will be approximately {predict_score(hours):.2f}.")
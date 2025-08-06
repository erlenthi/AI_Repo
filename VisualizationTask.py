import pandas as pd 
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split
from sklearn.metrics import  confusion_matrix, classification_report
import seaborn as sns 
import matplotlib.pyplot as plt
import plotly.express as px





#	Load dataset 
data = pd.read_csv('apple_quality.csv')
print(data.head(5))



columnsList = ['Size', 'Weight', 'Sweetness', 'Crunchiness', 'Juiciness', 'Ripeness', 'Acidity'] 


print(data['Quality'].value_counts()["good"])

plt.pie([data['Quality'].value_counts()["good"],data['Quality'].value_counts()["bad"]], labels=["Good", "Bad"])
plt.show()

plt.bar(["good", "bad"], [data['Quality'].value_counts()["good"],data['Quality'].value_counts()["bad"]])
plt.show()


for i in range (0,7): 
    sns.boxplot(x=columnsList[i], data=data)
    plt.title = columnsList[i]
    plt.show()

    sns.histplot(x=columnsList[i],data=data)
    plt.title = columnsList[i]
    plt.show()

sns.pairplot(data.drop(columns='A_id'), hue='Quality', palette='viridis')
plt.show()


#https://www.atlassian.com/data/charts/histogram-complete-guide
#https://seaborn.pydata.org/generated/seaborn.histplot.html

##ttps://www.geeksforgeeks.org/scatter-plot-using-plotly-in-python/
interactive_scatter = px.scatter_matrix(data, dimensions= columnsList, color='Quality')
interactive_scatter.show()

#https://stackoverflow.com/questions/20076195/what-is-the-most-efficient-way-of-counting-occurrences-in-pandas



sns.pairplot(data[['Size', 'Weight', 'Quality']], hue='Quality', palette='viridis')
plt.show()






print(data)


data['Quality'] = preprocessing.LabelEncoder().fit_transform(data['Quality'])

#https://medium.com/@szabo.bibor/how-to-create-a-seaborn-correlation-heatmap-in-python-834c0686b88e
sns.heatmap(data.drop(columns='A_id') .corr(), annot=True)
plt.show()


print(data)

#correlation heatmap https://medium.com/@szabo.bibor/how-to-create-a-seaborn-correlation-heatmap-in-python-834c0686b88e 
#boxmap https://www.kaggle.com/code/yugagrawal95/k-means-clustering-using-seaborn-visualization 




for i in range (0,7): 
    sns.boxplot(x=columnsList[i],data=data)
    plt.title = columnsList[i]
    plt.show()
    

    sns.histplot(x=columnsList[i],data=data)
    plt.title = columnsList[i]
    plt.show()


    for j in range (0,7): 
        if(i != j):
            sns.histplot(x=columnsList[i],y=columnsList[j],bins=50,data=data)
            plt.x = columnsList[i]
            plt.y = columnsList[j]
            plt.title = columnsList[j]
            plt.show()
    

    
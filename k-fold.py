import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression 

california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)
df['MedHouseValue'] = california.target

X = df.drop('MedHouseValue', axis=1)   # independent variables
y = df['MedHouseValue']                # dependent variable

model = LinearRegression()

# K-Fold Cross Validation (cv=5 means 5 folds)
scores = cross_val_score(model, X, y, cv=5, scoring='r2')

print("Cross-validation R² scores:", scores)
print("Average R²:", scores.mean())
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.datasets import fetch_california_housing
import pandas as pd

# Load dataset
california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)
df['MedHouseValue'] = california.target
print(df.head())

from sklearn.linear_model import LinearRegression

X = df[['MedInc', 'HouseAge', 'AveRooms']]  # multiple features
y = df['MedHouseValue']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(y_pred[:5])  # first 5 predictions

from sklearn.metrics import mean_squared_error, r2_score

print("R² Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

import matplotlib.pyplot as plt

plt.scatter(X_test['MedInc'], y_test, color='blue', label='Actual')
plt.scatter(X_test['MedInc'], y_pred, color='red', label='Predicted')
plt.xlabel('MedInc')
plt.ylabel('MedHouseValue')
plt.legend()
plt.show()


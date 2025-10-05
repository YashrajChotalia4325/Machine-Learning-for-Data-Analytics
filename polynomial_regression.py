import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing

# 1. Load dataset
california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)
df['MedHouseValue'] = california.target

# Use only one feature for visualization: Median Income
X = df[['MedInc']]
y = df['MedHouseValue']

# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Simple Linear Regression (baseline)
lin_model = LinearRegression()
lin_model.fit(X_train, y_train)
y_pred_lin = lin_model.predict(X_test)

# 4. Polynomial Regression (degree=2)
poly = PolynomialFeatures(degree=2, include_bias=False)  
X_poly_train = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_poly_train, y_train)
y_pred_poly = poly_model.predict(X_poly_test)

# 5. Evaluation
print("Simple Linear Regression R²:", r2_score(y_test, y_pred_lin))
print("Polynomial Regression R²:", r2_score(y_test, y_pred_poly))
print("Simple Linear Regression RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lin)))
print("Polynomial Regression RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_poly)))

# 6. Visualization
plt.scatter(X_test, y_test, color='blue', s=10, label='Actual')

# Sort for smooth plotting
sorted_idx = X_test['MedInc'].argsort()
plt.plot(X_test.iloc[sorted_idx], y_pred_lin[sorted_idx], color='green', label='Linear Fit')
plt.plot(X_test.iloc[sorted_idx], y_pred_poly[sorted_idx], color='red', label='Polynomial Fit (deg=2)')

plt.xlabel('Median Income')
plt.ylabel('House Value')
plt.legend()
plt.show()

# Import libraries
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# 1️⃣ Load dataset
california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)
df['MedHouseValue'] = california.target

# 2️⃣ Define features (X) and target (y)
X = df.drop('MedHouseValue', axis=1)  # all columns except target
y = df['MedHouseValue']               # target column

# 3️⃣ Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4️⃣ Initialize and train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 5️⃣ Predict on test set
y_pred = model.predict(X_test)

# 6️⃣ Evaluation metrics
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("R² Score:", r2)
print("MAE:", mae)
print("RMSE:", rmse)

# 7️⃣ Optional: Visualize actual vs predicted for one feature
plt.scatter(X_test['MedInc'], y_test, color='blue', label='Actual')
plt.scatter(X_test['MedInc'], y_pred, color='red', label='Predicted')
plt.xlabel('MedInc')
plt.ylabel('MedHouseValue')
plt.legend()
plt.show()

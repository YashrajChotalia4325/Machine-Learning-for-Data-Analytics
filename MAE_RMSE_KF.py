# Import libraries
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1️⃣ Load dataset
california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)
df['MedHouseValue'] = california.target

# 2️⃣ Define features and target
X = df.drop('MedHouseValue', axis=1)
y = df['MedHouseValue']

# 3️⃣ Initialize Linear Regression model
model = LinearRegression()

# 4️⃣ K-Fold Cross Validation (cv=5)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

r2_scores = []
mae_scores = []
rmse_scores = []

for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    
    # Train model
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    r2_scores.append(r2_score(y_test, y_pred))
    mae_scores.append(mean_absolute_error(y_test, y_pred))
    rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))

# 5️⃣ Print results
print("R² scores per fold:", r2_scores)
print("Average R²:", np.mean(r2_scores))
print("MAE per fold:", mae_scores)
print("Average MAE:", np.mean(mae_scores))
print("RMSE per fold:", rmse_scores)
print("Average RMSE:", np.mean(rmse_scores))

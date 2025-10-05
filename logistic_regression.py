import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load dataset
titanic = sns.load_dataset('titanic')
print(titanic.head())

# 2. Select features & target
df = titanic[['age', 'sex', 'pclass', 'survived']].dropna()

# Convert categorical "sex" → numerical (male=0, female=1)
df['sex'] = df['sex'].map({'male': 0, 'female': 1})

X = df[['age', 'sex', 'pclass']]
y = df['survived']

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# 5. Predictions
y_pred = model.predict(X_test)

# 6. Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

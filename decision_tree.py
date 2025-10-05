import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

data = {
    'Age': [22, 38, 26, 35, 35, 28, 42, 19],
    'Sex': ['male', 'female', 'female', 'male', 'male', 'female', 'male', 'female'],
    'Pclass': [3, 1, 3, 1, 3, 2, 1, 3],
    'Survived': [0, 1, 1, 0, 0, 1, 0, 1]
}

df = pd.DataFrame(data)
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
print(df)

X = df[['Age', 'Sex', 'Pclass']]
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Predictions:", y_pred)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

plt.figure(figsize=(12,6))
plot_tree(model, feature_names=['Age', 'Sex', 'Pclass'], 
          class_names=['Not Survived', 'Survived'], 
          filled=True, rounded=True)
plt.show()


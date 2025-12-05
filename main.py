import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Generate synthetic student data
np.random.seed(42)
n_samples = 100

data = {
    'age': np.random.randint(15, 20, n_samples),
    'gender': np.random.choice(['Male', 'Female'], n_samples),
    'study_hours': np.random.randint(1, 10, n_samples),
    'absences': np.random.randint(0, 15, n_samples),
    'parent_income': np.random.randint(20000, 100000, n_samples),
    'prior_grade': np.random.randint(60, 100, n_samples),
    'risk_flag': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]) # 1 indicates high risk
}

df = pd.DataFrame(data)

# Convert categorical variables to numerical using one-hot encoding
df = pd.get_dummies(df, columns=['gender'], drop_first=True)

# Prepare the data for the model
X = df.drop('risk_flag', axis=1)
y = df['risk_flag']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a Random Forest Classifier model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

print("Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Feature Importance
feature_importances = pd.Series(model.feature_importances_, index=X.columns)
feature_importances.nlargest(5).plot(kind='barh')
plt.title('Top 5 Feature Importances')
plt.show()
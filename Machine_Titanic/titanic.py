import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score 

#Load the Titanic dataset
data = pd.read_csv('Titanic-Dataset.csv')

# Display dataset information
print("Dataset Info: \n")
print(data.info())

#Preview the first few rows 
print("\n Dataset Preview: \n")
print(data.head())

#Apply One-Hot Encoding
data_one_hot = pd.get_dummies(data, columns=['Sex', 'Embarked'], drop_first=True)

#Display encoded dataset
print("\n One-Hot Encoded dataset:")
print(data_one_hot.head())

#Apply Label Encoding
label_encoder = LabelEncoder()
data['Pclass_encoded'] = label_encoder.fit_transform(data['Pclass'])

#Display encoded dataset
print("\n Label Encoded Dataset:")
print(data[['Pclass', 'Pclass_encoded']].head())

#Apply Frequency Encoding
data['Ticket_frequency'] = data['Ticket'].map(data['Ticket'].value_counts())

#Display frequency encoded feature
print("\n Frequency Encoded Feature:")
print(data[['Ticket', 'Ticket_frequency']].head())

X = data_one_hot.drop(columns=['Survived', 'Name', 'Ticket', 'Cabin'])
y = data['Survived']

#Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Train logistic regression model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

#Predict and evaluate 
y_pred = model.predict(X_test)
print("Accuracy with One-Hot Encoding:", accuracy_score(y_test, y_pred))

#Separate features 
categorical_features = data.select_dtypes(include=['object']).columns
numerical_features = data.select_dtypes(include=['int64', 'float64']).columns

print("\n Categorical Features: ", categorical_features.tolist())
print("\n Numerical Features: ", numerical_features.tolist())

#Display summary of categorical features
print("\n Categorical Features Summary:\n")
for col in categorical_features:
    print(f"{col}:\n", data[col].value_counts(), "\n")

#Display summary of numerical features
print("\n Numerical Features Summary:\n")
print(data[numerical_features].describe())


# Iris-Classifier-ML

🌸🤖 **Iris-Classifier-ML**

This project uses machine learning to classify flower species in the Iris dataset using scikit-learn.

## Description

The Iris dataset consists of 150 samples from each of three species of Iris (Iris setosa, Iris virginica, and Iris versicolor). Four features were measured from each sample: the lengths and the widths of the sepals and petals.

## Technologies Used

- Python
- scikit-learn
- matplotlib
- seaborn

## Instructions to Run

Clone the repository:

```bash
git clone https://github.com/ShamsRupak/Iris-Classifier-ML.git
```

Navigate into the project directory:

```bash
cd Iris-Classifier-ML
```

Run the main script:

```bash
python3 iris_classifier.py
```

## Sample Code Snippet

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
iris = load_iris()
X, y = iris.data, iris.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# Train model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Evaluate model
accuracy = model.score(X_test, y_test)
print(f"Accuracy: {accuracy}")
```

## Screenshots

![Decision Boundary Visualization](assets/decision_boundary.png)

## License

This project is licensed under the MIT License.


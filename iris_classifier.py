"""
Iris Classifier ML - Baseline Model
This script loads the Iris dataset and trains a Logistic Regression model.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


def load_and_split_data():
    """Load the Iris dataset and split into train/test sets."""
    iris = load_iris()
    X, y = iris.data, iris.target
    
    # Perform train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    return X_train, X_test, y_train, y_test, iris


def train_baseline_model(X_train, y_train):
    """Train a Logistic Regression model."""
    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the model and print metrics."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return y_pred


def main():
    """Main execution function."""
    print("Loading Iris dataset...")
    X_train, X_test, y_train, y_test, iris = load_and_split_data()
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    print("\nTraining Logistic Regression model...")
    model = train_baseline_model(X_train, y_train)
    
    print("\nEvaluating model...")
    y_pred = evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()

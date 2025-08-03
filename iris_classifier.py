"""
Iris Classifier ML - Baseline Model
This script loads the Iris dataset and trains a Logistic Regression model.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import argparse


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


def visualize_data(iris):
    """Visualize Iris dataset with pairplot."""
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    # Create pairplot
    g = sns.pairplot(df, hue='species_name', markers=["o", "s", "D"], 
                     palette='viridis', height=2.5)
    g.fig.suptitle('Iris Dataset Feature Relationships', y=1.02)
    plt.show()


def plot_confusion_matrix(y_test, y_pred, iris):
    """Plot confusion matrix as heatmap."""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=iris.target_names, 
                yticklabels=iris.target_names)
    plt.title('Confusion Matrix Heatmap')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()


def plot_feature_importance(model, iris):
    """Plot feature importance for tree-based models."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        plt.title("Feature Importances")
        plt.bar(range(len(importances)), importances[indices], 
                color='lightblue', edgecolor='navy')
        plt.xticks(range(len(importances)), 
                   [iris.feature_names[i] for i in indices], rotation=45)
        plt.tight_layout()
        plt.show()


def plot_decision_boundary(X, y, model, iris):
    """Plot decision boundaries for 2D feature space."""
    # Use only first two features for visualization
    X_reduced = X[:, :2]
    
    # Create mesh grid
    h = 0.02
    x_min, x_max = X_reduced[:, 0].min() - 1, X_reduced[:, 0].max() + 1
    y_min, y_max = X_reduced[:, 1].min() - 1, X_reduced[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Train a new model on reduced features
    model_2d = LogisticRegression(max_iter=200, random_state=42)
    model_2d.fit(X_reduced, y)
    
    # Predict on mesh grid
    Z = model_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.viridis)
    
    # Plot data points
    scatter = plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=y, 
                         cmap=plt.cm.viridis, edgecolor='black')
    
    plt.xlabel(iris.feature_names[0])
    plt.ylabel(iris.feature_names[1])
    plt.title('Decision Boundaries (First Two Features)')
    
    # Add legend
    handles, labels = scatter.legend_elements()
    plt.legend(handles, iris.target_names, title="Species")
    plt.show()


def train_decision_tree(X_train, y_train):
    """Train a Decision Tree model."""
    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_knn(X_train, y_train):
    """Train a K-Nearest Neighbors model."""
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)
    return model


def compare_models(X_train, X_test, y_train, y_test, iris):
    """Compare different models and their performance."""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=200, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
    }
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training {model_name}...")
        
        # Cross-validation
        cv_scores = cross_val_score(model, iris.data, iris.target, cv=5)
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Train on train set
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        results[model_name] = accuracy
        print(f"Test Set Accuracy: {accuracy:.4f}")
        
    return results


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train and evaluate Iris classifiers')
    parser.add_argument('--model', type=str, default='all',
                        choices=['logistic', 'tree', 'knn', 'all'],
                        help='Model to train: logistic, tree, knn, or all (default: all)')
    parser.add_argument('--no-viz', action='store_true',
                        help='Skip visualizations')
    return parser.parse_args()


def main():
    """Main execution function."""
    args = get_args()
    
    print("Loading Iris dataset...")
    X_train, X_test, y_train, y_test, iris = load_and_split_data()
    
    if not args.no_viz:
        visualize_data(iris)
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    if args.model == 'all':
        # Compare models
        results = compare_models(X_train, X_test, y_train, y_test, iris)
        
        print("\nTraining Decision Tree model for detailed evaluation...")
        model = train_decision_tree(X_train, y_train)
    elif args.model == 'logistic':
        print("\nTraining Logistic Regression model...")
        model = train_baseline_model(X_train, y_train)
    elif args.model == 'tree':
        print("\nTraining Decision Tree model...")
        model = train_decision_tree(X_train, y_train)
    elif args.model == 'knn':
        print("\nTraining K-Nearest Neighbors model...")
        model = train_knn(X_train, y_train)
    
    print("\nEvaluating model...")
    y_pred = evaluate_model(model, X_test, y_test)
    
    if not args.no_viz:
        # Plot confusion matrix
        plot_confusion_matrix(y_test, y_pred, iris)
        
        # Plot decision boundaries
        plot_decision_boundary(iris.data, iris.target, model, iris)
        
        # Plot feature importance for tree models
        plot_feature_importance(model, iris)


if __name__ == "__main__":
    main()

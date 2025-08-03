# 🌸 Iris-Classifier-ML 🤖

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A machine learning project that classifies Iris flower species using multiple algorithms and beautiful visualizations.

## 📋 Description

The Iris dataset is one of the most famous datasets in pattern recognition literature. This project implements and compares three different machine learning algorithms to classify iris flowers into three species based on their physical measurements.

### Dataset Details
- **150 samples** (50 from each species)
- **3 species**: Iris Setosa, Iris Versicolor, Iris Virginica
- **4 features**: Sepal Length, Sepal Width, Petal Length, Petal Width

## 🚀 Features

- ✅ Multiple ML algorithms (Logistic Regression, Decision Tree, K-Nearest Neighbors)
- 📊 Beautiful data visualizations with Seaborn
- 🎯 Model performance comparison
- 📈 Decision boundary visualization
- 🔥 Confusion matrix heatmaps
- 🌲 Feature importance analysis (for tree-based models)
- 💻 Command-line interface for model selection

## 🛠️ Technologies Used

- **Python 3.8+**
- **scikit-learn** - Machine Learning algorithms
- **matplotlib** - Plotting and visualizations
- **seaborn** - Statistical data visualization
- **numpy** - Numerical computing
- **pandas** - Data manipulation

## 📦 Installation

1. Clone the repository:
```bash
git clone https://github.com/ShamsRupak/Iris-Classifier-ML.git
cd Iris-Classifier-ML
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 🎮 Usage

### Basic Usage

Run all models with visualizations:
```bash
python iris_classifier.py
```

### Command Line Options

```bash
# Train specific model
python iris_classifier.py --model logistic  # Logistic Regression
python iris_classifier.py --model tree      # Decision Tree
python iris_classifier.py --model knn       # K-Nearest Neighbors

# Skip visualizations for faster execution
python iris_classifier.py --no-viz

# Combine options
python iris_classifier.py --model tree --no-viz
```

## 📊 Model Performance

| Model | Accuracy | Best Use Case |
|-------|----------|---------------|
| Logistic Regression | ~97.8% | Linear decision boundaries |
| Decision Tree | ~97.8% | Non-linear patterns, interpretability |
| K-Nearest Neighbors | ~100% | Complex decision boundaries |

## 🎨 Visualizations

The project generates several visualizations:

1. **Pairplot** - Shows relationships between all feature pairs
2. **Confusion Matrix** - Model prediction accuracy heatmap
3. **Decision Boundaries** - 2D visualization of classification regions
4. **Feature Importance** - Which features matter most (tree models)

## 💻 Code Example

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load and split data
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42
)

# Train Decision Tree
model = DecisionTreeClassifier(max_depth=3)
model.fit(X_train, y_train)

# Evaluate
accuracy = model.score(X_test, y_test)
print(f"Accuracy: {accuracy:.2%}")
```

## 🤝 Contributing

Contributions are welcome! Feel free to:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the Iris dataset
- scikit-learn documentation and examples
- The data science community for inspiration

---

⭐ If you found this project helpful, please give it a star!

Created with ❤️ by [Shams Rupak](https://github.com/ShamsRupak)


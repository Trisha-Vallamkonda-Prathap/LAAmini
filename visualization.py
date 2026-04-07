import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

def plot_heatmap(A, features):
    df = pd.DataFrame(A, columns=features)
    sns.heatmap(df.corr())
    plt.title("Correlation Heatmap")
    plt.show()

def plot_predictions(y_true, y_pred):
    plt.scatter(y_true, y_pred)
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Actual vs Predicted")
    plt.show()

def plot_eigenvalues(eigenvalues):
    plt.plot(sorted(eigenvalues, reverse=True), marker='o')
    plt.title("Eigenvalue Importance")

    plt.xlabel("Eigenvalue Index (Feature Direction)")
    plt.ylabel("Eigenvalue Magnitude (Importance)")

    plt.grid()
    plt.show()
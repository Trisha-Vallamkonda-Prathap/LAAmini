import numpy as np

def least_squares(A, b):
    return np.linalg.pinv(A.T @ A) @ A.T @ b

def predict(A, x):
    return A @ x

def print_dominant_eigenvector(eigenvalues, eigenvectors, features):
    # Find index of largest eigenvalue
    idx = np.argmax(eigenvalues)

    print("\n--- DOMINANT FEATURE COMBINATION ---")
    print(f"Eigenvalue (importance): {eigenvalues[idx]}\n")

    dominant_vector = eigenvectors[:, idx]

    # Show only important features (threshold)
    for feature, value in zip(features, dominant_vector):
        if abs(value) > 0.01:   # filter small values
            print(f"{feature}: {value:.4f}")


def eigen_analysis(A, features=None):
    cov = np.cov(A.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)

    if features is not None:
        print_dominant_eigenvector(eigenvalues, eigenvectors, features)

    return eigenvalues, eigenvectors
  
import numpy as np

def least_squares(A, b):
    return np.linalg.pinv(A.T @ A) @ A.T @ b

def predict(A, x):
    return A @ x

def eigen_analysis(A):
    cov = np.cov(A.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    return eigenvalues, eigenvectors
from data_loader import load_data
from matrix_analysis import compute_rank, vector_spaces, select_basis
from orthogonalization import gram_schmidt, project
from prediction import least_squares, predict, eigen_analysis
from visualization import plot_heatmap, plot_predictions, plot_eigenvalues

# Load data
A, b, features = load_data()

print("\n--- MATRIX REPRESENTATION ---")
print("Shape of A:", A.shape)
print("First 5 rows of A:\n", A[:5])
print("First 5 prices:\n", b[:5])

# Matrix analysis
rank = compute_rank(A)
rank, nullity = vector_spaces(A)

print("\n--- MATRIX SIMPLIFICATION ---")
print("Total features:", A.shape[1])
print("Rank:", rank)
print("Nullity:", nullity)

# Basis
basis = select_basis(A)
print("\n--- BASIS SELECTION ---")
print("Basis shape:", basis.shape)

# Orthogonalization
Q = gram_schmidt(basis)
print("\n--- ORTHOGONALIZATION ---")
print("Q matrix shape:", Q.shape)

# Projection
A_proj = project(A, Q)
print("\n--- PROJECTION ---")
print("Projected matrix shape:", A_proj.shape)

# Prediction
x = least_squares(A_proj, b)
y_pred = predict(A_proj, x)

print("\n--- LEAST SQUARES PREDICTION ---")
print("First 5 Actual Prices:", b[:5].flatten())
print("First 5 Predicted Prices:", y_pred[:5].flatten())

# Eigen analysis
eigenvalues, eigenvectors = eigen_analysis(A, features)

print("\n--- EIGENVALUE ANALYSIS ---")
print("Eigenvalues:\n", eigenvalues)

# Visualization
plot_heatmap(A, features)
plot_predictions(b, y_pred)
plot_eigenvalues(eigenvalues)
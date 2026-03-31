import numpy as np

def compute_rank(A):
    return np.linalg.matrix_rank(A)

def vector_spaces(A):
    rank = np.linalg.matrix_rank(A)
    nullity = A.shape[1] - rank
    return rank, nullity

def select_basis(A):
    U, S, Vt = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    basis = Vt[:rank]
    return basis.T
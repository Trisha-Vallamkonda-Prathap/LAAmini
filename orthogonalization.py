import numpy as np

def gram_schmidt(A):
    Q = []
    for a in A.T:
        for q in Q:
            a = a - np.dot(q, a) * q
        norm = np.linalg.norm(a)
        if norm > 1e-10:
            a = a / norm
            Q.append(a)
    return np.array(Q).T

def project(A, Q):
    return (A @ Q) @ Q.T
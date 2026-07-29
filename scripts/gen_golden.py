import numpy as np

np.random.seed(42)

SEQ_LEN = 4
D_MODEL = 4
D_K     = 4
FRAC    = 8

def to_fixed(arr):
    return np.round(arr * (2**FRAC)).astype(int)

X  = np.round(np.random.uniform(-2, 2, size=(SEQ_LEN, D_MODEL)), 3)
Wq = np.round(np.random.uniform(-1, 1, size=(D_MODEL, D_K)), 3)

Q = X @ Wq

print("-- X (seq_len x d_model), valores reais:")
print(X)
print("\n-- Wq (d_model x d_k), valores reais:")
print(Wq)
print("\n-- Q esperado = X . Wq, valores reais:")
print(Q)

print("\n-- X em Q8.8 (fixed-point ints):")
print(to_fixed(X).tolist())
print("\n-- Wq em Q8.8 (fixed-point ints):")
print(to_fixed(Wq).tolist())
print("\n-- Q esperado em Q8.8 (fixed-point ints, referência p/ comparação com tolerância):")
print(to_fixed(Q).tolist())

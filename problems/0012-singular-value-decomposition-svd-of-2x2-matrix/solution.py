import torch
def svd_2x2_singular_values(A: torch.Tensor):
    ata = A.T @ A
    eigvals, V = torch.linalg.eigh(ata)             # real, ascending
    idx = torch.argsort(eigvals, descending=True)
    eigvals, V = eigvals[idx], V[:, idx]
    S = torch.sqrt(eigvals.clamp(min=0))            # guard against tiny negatives
    U = (A @ V) / S                                 # divides column j by S[j]
    return U, S, V.T
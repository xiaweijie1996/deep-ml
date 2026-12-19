import torch

def solve_jacobi(A, b, n) -> torch.Tensor:
    A = torch.as_tensor(A, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64)

    d = torch.diagonal(A)        # a_ii
    R = A - torch.diag(d)        # off-diagonal part of A
    x = torch.zeros_like(b)

    for _ in range(n):
        x = (b - R @ x) / d      # every x[i] uses only the previous iterate

    return torch.round(x, decimals=4)
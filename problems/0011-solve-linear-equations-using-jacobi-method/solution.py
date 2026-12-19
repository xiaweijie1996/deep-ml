import torch

def solve_jacobi(A, b, n) -> torch.Tensor:
    """
    Solve Ax = b using the Jacobi iterative method for n iterations.
    A: (m,m) tensor; b: (m,) tensor; n: number of iterations.
    Returns a 1-D tensor of length m, rounded to 4 decimals.
    """
    A_t = torch.as_tensor(A, dtype=torch.float)
    b_t = torch.as_tensor(b, dtype=torch.float)
    # Your implementation here
    x = torch.zeros_like(b)

    for _iter in range(n):
        for i in range(x.shape[0]):
            x[i] = (b[i]-torch.matmul(A[i,:],x) + A[i,i]*x[i]) /A[i,i]

    return x

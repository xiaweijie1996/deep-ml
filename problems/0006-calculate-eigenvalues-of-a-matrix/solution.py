import torch

def calculate_eigenvalues(matrix: torch.Tensor) -> torch.Tensor:
    """
    Compute eigenvalues of a 2x2 matrix using PyTorch.
    Input: 2x2 tensor; Output: 1-D tensor with the two eigenvalues in descending order (highest to lowest).
    """
    # Your implementation here
    trace = -torch.trace(matrix)
    det = torch.linalg.det(matrix)
    lamda1 = (-trace+torch.sqrt(trace**2-4*det))/2
    lamda2 = (-trace-torch.sqrt(trace**2-4*det))/2
    return torch.tensor([lamda1, lamda2])

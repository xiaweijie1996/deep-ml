# Cell 1
import torch

def reshape_matrix(a, new_shape) -> torch.Tensor:
    """
    Reshape a 2D matrix `a` to shape `new_shape` using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a tensor of shape `new_shape`, or an empty tensor (`torch.tensor([])`)
    if the number of elements does not match.
    """
    # Your implementation here
    a = torch.as_tensor(a)
    
    # Check if shape is correct
    if a.ndim != 2:
        return torch.Tensor([])
    
    if a.shape[0] * a.shape[1] != new_shape[0] * new_shape[1]:
        return torch.Tensor([])
    
    return a.reshape(new_shape)
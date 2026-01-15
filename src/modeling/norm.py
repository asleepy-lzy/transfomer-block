import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupRMSNorm(nn.Module):
    """Group RMS Norm module
    This is a variant of RMS Norm that \
        evenly splits the hidden dimension into groups, and \
        applies root-mean-square normalization with \
            learnable scaling transformation on each i-th group individually.
    """
    
    def __init__(self, 
        hidden_size: int, 
        group_size: int,
        eps: float = 1e-5,
        init_range: tuple = (-1.0, 1.0),
        init_seed: int = 42,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> None:
        """Initialize Group RMS Norm module
        
        Args:
            hidden_size(int): hidden dimension size
            group_size(int): group size
            eps(float, default = 1e-5): epsilon
            init_range(tuple, default = (-1.0, 1.0)): the range of the uniform distribution to initialize learnable scaling parameters
            init_seed(int, default = 42): seed for the initialization
            dtype(torch.dtype, default = torch.float32): parameter dtype
            device(str, default = "cpu"): parameter device
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.group_size = group_size
        self.eps = eps
        self.num_groups = hidden_size // group_size
        self.init_range = init_range
        self.init_seed = init_seed
        self.dtype = dtype
        self.device = device
        self.weight = nn.Parameter(torch.empty(self.num_groups, group_size, dtype=self.dtype, device=self.device))
        self.reset_parameters()
        
    def forward(self, input : torch.Tensor) -> torch.Tensor:
        """The forward pass for Group RMS Norm module

        Args:
            input(torch.Tensor): input tensor, with shape: [batch_size, seq_len, hidden_size]
            
        Returns:
            output(torch.Tensor): normalized output tensor, with shape: [batch_size, seq_len, hidden_size]
        """

        [batch_size, seq_len, hidden_size] = input.shape
        x = input
        x = x.reshape(batch_size, seq_len, self.num_groups, self.group_size)
        x = x.contiguous()
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        normal = torch.div(x,rms)
        y = self.weight.reshape(1,1,self.num_groups,self.group_size) * normal

        y= y.reshape(batch_size, seq_len, hidden_size)
        y=y.to(input.dtype)
        return y

    
    def reset_parameters(self) -> None:
        """Initialize learnable scaling parameters for Group RMS Norm from a uniform distribution"""
        top, bottom = self.init_range
        with torch.no_grad():
            generator = torch.Generator(device=self.device)
            generator.manual_seed(self.init_seed)
            self.weight.uniform_(top, bottom, generator=generator)

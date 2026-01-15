from enum import Enum
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed import ProcessGroup



    
class MLPActivationType(Enum):
    RELU = "relu"
    GELU = "gelu"
    SILU = "silu"
    SIGMOID = "sigmoid"
    BILINEAR = "bilinear"


class DenseMLPWithLoRA(nn.Module):
    """Dense MLP module with LoRA adapters
    This is a GLU-style dense MLP layer with LoRA adapters.
    """
    
    def __init__(self,
        hidden_size: int,
        ffh_size: int,
        activation_type: MLPActivationType = MLPActivationType.SILU,
        init_base_seed: int = 42,
        lora_rank: int = 0,
        lora_alpha: Optional[float] = None,
        lora_dropout_rate: float = 0.0,
        lora_dropout_seed: int = 42,
        lora_init_base_seed: int = 42,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ):
        """Initialize Dense MLP module with LoRA adapters
        Args:
            hidden_size(int): hidden dimension size
            ffh_size(int): hidden dimension size
            activation_type(MLPActivationType, default = "silu"): activation type
            init_base_seed(int, default = 42): seed for base weight initialization
            lora_rank(int, default = 0): lora rank, if 0, then no lora to apply
            lora_alpha(Optional[float], default = None): lora alpha, if None, then set to lora_rank
            lora_dropout_rate(float, default = 0.0): lora dropout rate
            lora_dropout_seed(int, default = 42): lora dropout seed
            lora_init_base_seed(int, default = 42): seed for lora weight initialization
            dtype(torch.dtype, default = torch.float32): parameter dtype
            device(str, default = "cpu"): parameter device
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.ffh_size = ffh_size
        self.activation_type = activation_type
        self.init_base_seed = init_base_seed
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha 
        if self.lora_alpha is None and self.lora_rank > 0:
            self.lora_alpha = self.lora_rank
        self.lora_dropout_rate = lora_dropout_rate
        self.lora_dropout_seed = lora_dropout_seed
        self.lora_init_base_seed = lora_init_base_seed
        self.dtype = dtype
        self.device = device
        self.w_up= nn.Parameter(torch.empty(self.hidden_size, self.ffh_size, dtype=self.dtype, device=self.device))
        self.w_down= nn.Parameter(torch.empty(self.ffh_size, self.hidden_size, dtype=self.dtype, device=self.device))
        self.w_gate= nn.Parameter(torch.empty(self.hidden_size, self.ffh_size, dtype=self.dtype, device=self.device))
        self.a_r=nn.Parameter(torch.empty(self.hidden_size,self.lora_rank, dtype=self.dtype, device=self.device))
        self.b_r=nn.Parameter(torch.empty(self.lora_rank,self.hidden_size, dtype=self.dtype, device=self.device))
        self.reset_parameters()
        
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """The forward pass of the Dense MLP module with LoRA adapters
        
        Args:
            input(torch.Tensor): input tensor, with shape: [batch_size, seq_len, hidden_size]
            
        Returns:
            output(torch.Tensor): output tensor, with shape: [batch_size, seq_len, hidden_size]
        """
        in_dtype  = input.dtype
        in_device = input.device
        input=input.to(dtype=self.dtype, device=self.device)
        x_1=torch.einsum('bsh,hf->bsf',input,self.w_gate)
        if self.activation_type == MLPActivationType.RELU:
            x_1=torch.nn.functional.relu(x_1)
        elif self.activation_type == MLPActivationType.GELU:
            x_1=torch.nn.functional.gelu(x_1)
        elif self.activation_type == MLPActivationType.SILU:
            x_1=torch.nn.functional.silu(x_1)
        elif self.activation_type == MLPActivationType.SIGMOID:
            x_1=torch.nn.functional.sigmoid(x_1)
        elif self.activation_type == MLPActivationType.BILINEAR:
            pass
        else:
            raise ValueError(f"Unknown activation type: {self.activation_type}")
        x_2=torch.einsum('bsh,hf->bsf',input,self.w_up)
        x=x_1 * x_2
        x_mlp = torch.einsum('bsf,fh->bsh',x,self.w_down)
        if self.lora_rank > 0:
            XA = torch.einsum('bsh,hr->bsr', input, self.a_r)  # [b, s, r]
            delta = torch.einsum('bsr,rh->bsh', XA, self.b_r)  # [b, s, h]
            x_mask=(self.lora_alpha / self.lora_rank)*delta
            torch.manual_seed(self.lora_dropout_seed)
            x_mlp_mask=F.dropout(x_mask,p=self.lora_dropout_rate)
            out = x_mlp + x_mlp_mask
        else:
            out =  x_mlp
        out = out.to(dtype=in_dtype, device=in_device)
        return out
    
    def reset_parameters(self):
        """Initialize the weights of the Dense MLP module with LoRA adapters
        from a normal distribution (or a uniform distribution for lora weights)
        """
        generator_1 = torch.Generator(device=self.device)
        generator_1.manual_seed(self.init_base_seed+1)
        generator_2 = torch.Generator(device=self.device)
        generator_2.manual_seed(self.init_base_seed+2)
        generator_3 = torch.Generator(device=self.device)
        generator_3.manual_seed(self.init_base_seed+3)
        generator2_1 = torch.Generator(device=self.device)
        generator2_1.manual_seed(self.lora_init_base_seed+1)
        generator2_2 = torch.Generator(device=self.device)
        generator2_2.manual_seed(self.lora_init_base_seed+2)
        with torch.no_grad():

            if self.activation_type in {MLPActivationType.SIGMOID, MLPActivationType.BILINEAR}:
                nn.init.xavier_normal_(self.w_down, generator=generator_3)
                nn.init.xavier_normal_(self.w_up, generator=generator_1)
                nn.init.xavier_normal_(self.w_gate, generator=generator_2)
            else:
                nn.init.kaiming_normal_(self.w_up.T,  mode='fan_in',    
                                        nonlinearity='relu', generator=generator_1)
                nn.init.kaiming_normal_(self.w_down.T,  mode='fan_in',    
                                        nonlinearity='relu', generator=generator_3)
                nn.init.kaiming_normal_(self.w_gate.T,   mode='fan_in',    
                                        nonlinearity='relu', generator=generator_2)

            if self.lora_rank > 0:
                if self.activation_type in {MLPActivationType.SIGMOID, MLPActivationType.BILINEAR}:
                    nn.init.xavier_uniform_(self.a_r, generator=generator2_1)
                    nn.init.xavier_uniform_(self.b_r, generator=generator2_2)
                else:
                    nn.init.kaiming_uniform_(self.a_r, generator=generator2_1)
                    nn.init.kaiming_uniform_(self.b_r, generator=generator2_2)






    
class SparseMLPWithLoRA(nn.Module):
    """Sparse MLP module with LoRA adapters
    This is a GLU-style sparse MLP layer with LoRA adapters, \
        where the sparcity is implemented as Mixture of Experts (MoE), \
            and each expert is a dense MLP with LoRA adapters.
    """
    
    def __init__(self,
        hidden_size: int,
        ffh_size: int,
        activation_type: MLPActivationType = MLPActivationType.SILU,
        num_experts: int = 1,
        moe_topk: int = 1,
        rank: int = 0,
        world_size: int = 1,
        process_group: Optional[ProcessGroup] = None,
        init_mean: float = 0.0,
        init_std: float = 1.0,
        init_base_seed: int = 42,
        lora_rank: int = 0,
        lora_alpha: Optional[float] = None,
        lora_dropout_rate: float = 0.0,
        lora_dropout_seed: int = 42,
        lora_init_base_seed: int = 42,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ):
        """Initialize Sparse MLP module with LoRA adapters
        
        Args:
            hidden_size(int): hidden dimension size
            ffh_size(int): hidden dimension size
            activation_type(MLPActivationType, default = MLPActivationType.SILU): activation type
            num_experts(int, default = 1): number of (global) experts, which can deduce expert_size = ffh_size // num_experts
            moe_topk(int, default = 1): topk-routing for MoE to control the sparcity
            rank(int, default = 0): rank
            world_size(int, default = 1): world size
            process_group(Optional[ProcessGroup], default = None): the process group (which will not be used for this simpler module yet)
            init_mean(float, default = 0.0): mean for the initialization
            init_std(float, default = 1.0): std for the initialization
            init_base_seed(int, default = 42): seed for the initialization
            lora_rank(int, default = 0): lora rank
            lora_alpha(Optional[float], default = None): lora alpha
            lora_dropout_rate(float, default = 0.0): lora dropout rate
            lora_dropout_seed(int, default = 42): lora dropout seed
            lora_init_base_seed(int, default = 42): seed for lora weight initialization
            dtype(torch.dtype, default = torch.float32): parameter dtype
            device(str, default = "cpu"): parameter device
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.ffh_size = ffh_size
        self.activation_type = activation_type
        self.num_experts = num_experts
        self.moe_topk = moe_topk
        self.rank = rank
        self.world_size = world_size
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout_rate = lora_dropout_rate
        self.lora_dropout_seed = lora_dropout_seed
        self.lora_init_base_seed = lora_init_base_seed
        self.dtype = dtype
        self.device = device
        self.init_base_seed = init_base_seed
        self.G=nn.Parameter(torch.empty(hidden_size,num_experts,dtype=torch.float32,device=self.device))
        self.init_mean = init_mean
        self.init_std = init_std
        self.reset_parameters()
        self.export = nn.ModuleList()
        self.nle=self.num_experts//self.world_size
        for i in range(self.nle):
            export=DenseMLPWithLoRA(
                hidden_size=self.hidden_size,
                ffh_size=self.ffh_size // self.num_experts,
                activation_type=self.activation_type,
                init_base_seed=self.init_base_seed + i + self.rank * self.nle,
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
                lora_dropout_rate=self.lora_dropout_rate,
                lora_dropout_seed=self.lora_dropout_seed + i + self.rank * self.nle,
                lora_init_base_seed=self.lora_init_base_seed + i + self.rank * self.nle,
                dtype=torch.float32,
                device=self.device,
            )
            self.export.append(export)
        
        
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """The forward pass of the Sparse MLP module with LoRA adapters
        
        Args:
            input(torch.Tensor): input tensor, with shape: [batch_size, seq_len, hidden_size]
            
        Returns:
            output(torch.Tensor): output tensor, with shape: [batch_size, seq_len, hidden_size]
        """
        [b,s,h] = input.shape
        X_t=input.reshape(b*s,h)
        X_t=X_t.to(dtype=torch.float32,device=self.device)
        P = torch.einsum('bh,he->be', X_t, self.G).to(dtype=torch.float32, device=self.device)
        X_s = torch.softmax(P, dim=-1).to(dtype=torch.float32, device=self.device)
        X_W,topk_indices=torch.topk(X_s,self.moe_topk,dim=1,largest=True,sorted=False)
        sum=X_W.sum(dim=-1,keepdim=True)
        topk_gates=X_W/sum
        O_part = torch.zeros(b*s, h, dtype=torch.float32, device=self.device)

        start = self.nle*self.rank

        for i,expert in enumerate(self.export):
            expert_index = int(start + i)
            mask = (topk_indices == expert_index)
            if mask.sum() == 0:
                continue
            rows,cols = torch.nonzero(mask, as_tuple=True)
            x_in=input.reshape(b*s,h)[rows].to(dtype=self.dtype, device=self.device)
            x_in = x_in.unsqueeze(1).to(dtype=self.dtype, device=self.device)   
            y_out = expert.forward(x_in).to(dtype=torch.float32, device=self.G.device)
            y_out = y_out.squeeze(1).to(dtype=torch.float32, device=self.G.device)
            W = topk_gates[rows, cols].to(device=self.G.device, dtype=torch.float32).unsqueeze(1)
            O_part[rows] += (W * y_out)

        output = O_part.reshape(b,s,h)
        output = output.to(dtype=input.dtype, device=input.device)
        return output
        
    def reset_parameters(self):
        """Initialize the weights of each local expert from its own distribution \
            and the gating layer from a normal distribution
        """
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.init_base_seed)
        with torch.no_grad():
            nn.init.normal_(self.G, mean=self.init_mean, std=self.init_std, generator=generator)


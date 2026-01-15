from typing import Optional, Tuple, Sequence, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed import ProcessGroup

# from assignment1 implementations
from .vocab_emb import ParallelVocabEmbedding
from .pos_emb import NTKAwareRoPE
from .norm import GroupRMSNorm

# from assignment2 implementations
from .mlp import (
    MLPActivationType,
    DenseMLPWithLoRA,
    SparseMLPWithLoRA,
)

# from assignment3 implementations
from .attention import (
    AttnQKVPackFormat,
    AttnQKVLayout,
    OfflineSlidingWindowAttn,
    OnlineSlidingWindowAttn,
)

from .config import (
    BaseConfig,
    config_dataclass,
    make_required_field,
    make_fixed_field,
)


@config_dataclass
class TransformerConfig(BaseConfig):
    """Transformer Configurations Dataclass"""
    
    num_layers: int = make_required_field()
    hidden_size: int = make_required_field()
    ffh_size: int = make_required_field()
    max_seq_len: int = make_required_field()
    param_dtype: torch.dtype = torch.float32
    param_device: str = "cpu"
    init_base_seed: int = 42
    
    # fixed distributed configurations
    rank: int = make_fixed_field(0)
    world_size: int = make_fixed_field(1)
    process_group: Optional[ProcessGroup] = make_fixed_field(None)
    
    # vocab embedding configurations
    vocab_size: int = make_required_field()
    vocab_init_mean: float = 0.0
    vocab_init_std: float = 1.0
    
    # positional embedding configurations
    rope_base: int = 10000
    rope_ratio: int = 1
    rope_dynamic: bool = False
    
    # normalization configurations
    group_size: Optional[int] = None
    eps: float = 1e-5
    norm_init_range: tuple = (-1.0, 1.0)
    
    # projection configurations
    proj_init_seed: int = 42
    proj_init_mean: float = 0.0
    proj_init_std: float = 1.0
    lm_head_tied: bool = False
    
    # attention configurations
    online_attn_block_size: Optional[int] = None # NOTE: if None, then use offline mode, otherwise use online mode
    head_dim: int = make_required_field()
    num_q_head: int = make_required_field()
    num_kv_head: int = make_required_field()
    qkv_pack_format: AttnQKVPackFormat = AttnQKVPackFormat.Q_K_V
    qkv_layout: AttnQKVLayout = AttnQKVLayout.BSHD
    window_size: Optional[int] = None
    causal: bool = False
    softmax_dropout_rate: float = 0.0
    softmax_dropout_seed: int = 42
    softmax_scale: Optional[float] = None
    softmax_cap: Optional[float] = None
    softmax_temp: float = 1.0
    softmax_clip_range: Tuple[float, float] = (0., 1.)
    apply_qk_norm: bool = False
    qk_norm_group_size: Optional[int] = None # NOTE: the other configurations of qk norm are the same as the ones of normalization above
    
    # dense mlp configurations
    activation_type: MLPActivationType = MLPActivationType.SILU
    lora_rank: int = 0
    lora_alpha: Optional[float] = None
    lora_dropout_rate: float = 0.0
    lora_dropout_seed: int = 42
    lora_init_base_seed: int = 42
    
    # sparse mlp configurations (optional)
    num_experts: Optional[int] = None # NOTE: if None, then use dense mlp, otherwise use sparse mlp
    moe_topk: int = 1
    gate_init_mean: float = 0.0
    gate_init_std: float = 1.0


class TransformerDecoderKVCache(nn.Module):
    """Transformer KV cache module
    This is a simple module to manage cached past key-value pairs for each transformer decoder layer \
        tradeoff memory footprint for avoiding redundant computation during inference.
    """
    def __init__(
        self,
        qkv_layout: AttnQKVLayout = AttnQKVLayout.BSHD,
        num_layers: int = 1,
    ):
        """Initialize Transformer KV cache module
        
        Args:
            qkv_layout (AttnQKVLayout, optional): Layout of the q, k, v tensors. Defaults to AttnQKVLayout.BSHD.
            num_layers (int, optional): Number of transformer layers. Defaults to 1.
        """
        super().__init__()
        self.qkv_layout = qkv_layout
        self.num_layers = num_layers
        # Cache 存储
        self._cache = {}

    def has(self, layer_idx: int) -> bool:
        """Check if cached past key-value pairs exist for a specific layer
        
        Args:
            layer_idx (int): Layer index

        Returns:
            bool: True if cached past key-value pairs exist for the layer, False otherwise
        """
        return layer_idx in self._cache

    def get(
        self, 
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Get cached past key-value pairs with their optional cumulative sequence lengths for a specific layer
        
        Args:
            layer_idx (int): Layer index

        Returns:
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]: (k, v, optional cu_seqlens)
            
        Raises:
            KeyError: If cached past key-value pairs do not exist for the layer
        """
        if layer_idx not in self._cache:
            raise KeyError(f"{layer_idx} not exist")
        k, v, cu_seqlens = self._cache[layer_idx]
        return k, v, cu_seqlens

    def set(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> None:
        """Set cached past key-value pairs with their optional cumulative sequence lengths for a specific layer
        
        Args:
            layer_idx (int): Layer index
            k (torch.Tensor): Key tensor to set
            v (torch.Tensor): Value tensor to set
            cu_seqlens (Optional[torch.Tensor], optional): Cumulative sequence lengths for the key-value pairs to set. Defaults to None.
            NOTE: The `cu_seqlens` must be provided if the `qkv_layout` is AttnQKVLayout.THD
        """
        self._cache[layer_idx] = (k, v, cu_seqlens)

    def append(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> None:
        """Dynamically append current cached past key-value pairs with their optional cumulative sequence lengths to the existing ones for a specific layer
        
        Args:
            layer_idx (int): Layer index
            k (torch.Tensor): Key tensor to append
            v (torch.Tensor): Value tensor to append
            cu_seqlens (Optional[torch.Tensor], optional): Cumulative sequence lengths for the key-value pairs to append. Defaults to None.
            NOTE: The `cu_seqlens` must be provided if the `qkv_layout` is AttnQKVLayout.THD, \
                and all of the pass-in arguments should be consistent with the existing ones.
        """
        if not self.has(layer_idx):
            self.set(layer_idx, k, v, cu_seqlens)
            return
        past_k, past_v, past_cu_seqlens = self._cache[layer_idx]
        
        if self.qkv_layout == AttnQKVLayout.BSHD:
            new_k = torch.cat([past_k, k], dim=1)
            new_v = torch.cat([past_v, v], dim=1)
            new_cu_seqlens = None

        elif self.qkv_layout == AttnQKVLayout.SBHD:
            new_k = torch.cat([past_k, k], dim=0)
            new_v = torch.cat([past_v, v], dim=0)
            new_cu_seqlens = None

        elif self.qkv_layout == AttnQKVLayout.THD:
            if past_cu_seqlens is not None and cu_seqlens is not None:
               
                past_seqlens = past_cu_seqlens[1:] - past_cu_seqlens[:-1]  
                new_seqlens = cu_seqlens[1:] - cu_seqlens[:-1]  
                batch_size = len(past_seqlens)
                
                
                k_parts = []
                v_parts = []
                for bi in range(batch_size):
                    
                    past_start = past_cu_seqlens[bi].item()
                    past_end = past_cu_seqlens[bi + 1].item()
                    new_start = cu_seqlens[bi].item()
                    new_end = cu_seqlens[bi + 1].item()
                    
                    k_parts.append(past_k[past_start:past_end])
                    k_parts.append(k[new_start:new_end])
                    v_parts.append(past_v[past_start:past_end])
                    v_parts.append(v[new_start:new_end])
                
                new_k = torch.cat(k_parts, dim=0)
                new_v = torch.cat(v_parts, dim=0)
                
                combined_seqlens = past_seqlens + new_seqlens
                new_cu_seqlens = torch.cat([
                    torch.zeros(1, dtype=cu_seqlens.dtype, device=cu_seqlens.device),
                    combined_seqlens.cumsum(dim=0)
                ], dim=0).to(dtype=cu_seqlens.dtype)
  
        self._cache[layer_idx] = (new_k, new_v, new_cu_seqlens)
    
    def reset(self):
        """Clear the cache memory and reset to the initial state
        """
        self._cache = {}
    

class TransformerDecoderLayer(nn.Module):
    """Transformer Decoder Layer module
    This is a variant of transformer decoder layer, consisting of two sub-layers: \
            one offline / online self-attention layer, along with qkv projection, ntk-aware rope and out projection, \
            and one dense / sparse feed-forward mlp layer, supporting LoRA adaption intrinsically, \
        which are concatenated sequentially with residual connections and group rms normalization.
    """
    
    def __init__(
        self,
        config: TransformerConfig,
        layer_idx: int = 0,
    ):
        """Initialize Transformer Decoder Layer module
        
        Args:
            config (TransformerConfig): transformer configuration
            layer_idx (int): layer index, in the range of [0, num_layers). Defaults to 0.
        """
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        
      
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.num_q_head = config.num_q_head
        self.num_kv_head = config.num_kv_head
        self.qkv_layout = config.qkv_layout
        self.qkv_pack_format = config.qkv_pack_format
        
        
        self.q_size = config.num_q_head * config.head_dim
        self.kv_size = config.num_kv_head * config.head_dim
        
        
        self.attn_norm = GroupRMSNorm(
            hidden_size=config.hidden_size,
            group_size=config.group_size if config.group_size is not None else config.hidden_size,
            eps=config.eps,
            init_range=config.norm_init_range,
            init_seed=config.init_base_seed + layer_idx + 1,
            dtype=config.param_dtype,
            device=config.param_device,
        )
        

        self.qkv_proj = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.q_size + 2 * self.kv_size,
                dtype=config.param_dtype,
                device=config.param_device,
            )
        )
        
       
        self.rope = NTKAwareRoPE(
            dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            base=config.rope_base,
            ratio=config.rope_ratio,
            dynamic=config.rope_dynamic,
            dtype=config.param_dtype,
            device=config.param_device,
        )
        
        
        self.use_online_attn = (
            config.online_attn_block_size is not None and 
            config.qkv_layout == AttnQKVLayout.BSHD and
            config.qkv_pack_format == AttnQKVPackFormat.Q_K_V
        )
        
        if self.use_online_attn:
            self.attn = OnlineSlidingWindowAttn(
                seqlen_q=config.max_seq_len,
                seqlen_kv=config.max_seq_len,
                block_size_q=config.online_attn_block_size,
                block_size_kv=config.online_attn_block_size,
                head_dim=config.head_dim,
                num_q_head=config.num_q_head,
                num_kv_head=config.num_kv_head,
                window_size=config.window_size,
                causal=config.causal,
                softmax_scale=config.softmax_scale,
                softmax_cap=config.softmax_cap,
                softmax_temp=config.softmax_temp,
                apply_qk_norm=config.apply_qk_norm,
                group_size=config.qk_norm_group_size,
                eps=config.eps,
                init_range=config.norm_init_range,
                init_seed=config.init_base_seed + layer_idx + 2,
                dtype=config.param_dtype,
                device=config.param_device,
            )
        else:
            self.attn = OfflineSlidingWindowAttn(
                head_dim=config.head_dim,
                num_q_head=config.num_q_head,
                num_kv_head=config.num_kv_head,
                qkv_pack_format=AttnQKVPackFormat.Q_K_V,  
                qkv_layout=config.qkv_layout,
                window_size=config.window_size,
                causal=config.causal,
                softmax_dropout_rate=config.softmax_dropout_rate,
                softmax_dropout_seed=config.softmax_dropout_seed + layer_idx,
                softmax_scale=config.softmax_scale,
                softmax_cap=config.softmax_cap,
                softmax_temp=config.softmax_temp,
                softmax_clip_range=config.softmax_clip_range,
                apply_qk_norm=config.apply_qk_norm,
                group_size=config.qk_norm_group_size,
                eps=config.eps,
                init_range=config.norm_init_range,
                init_seed=config.init_base_seed + layer_idx + 2,
                dtype=config.param_dtype,
                device=config.param_device,
            )
        

        self.o_proj = nn.Parameter(
            torch.empty(
                self.q_size,
                config.hidden_size,
                dtype=config.param_dtype,
                device=config.param_device,
            )
        )
        
        
        self.mlp_norm = GroupRMSNorm(
            hidden_size=config.hidden_size,
            group_size=config.group_size if config.group_size is not None else config.hidden_size,
            eps=config.eps,
            init_range=config.norm_init_range,
            init_seed=config.init_base_seed + layer_idx + 3,
            dtype=config.param_dtype,
            device=config.param_device,
        )
        
        
        if config.num_experts is not None:
            self.mlp = SparseMLPWithLoRA(
                hidden_size=config.hidden_size,
                ffh_size=config.ffh_size,
                activation_type=config.activation_type,
                num_experts=config.num_experts,
                moe_topk=config.moe_topk,
                rank=config.rank,
                world_size=config.world_size,
                process_group=config.process_group,
                init_mean=config.gate_init_mean,
                init_std=config.gate_init_std,
                init_base_seed=config.init_base_seed + layer_idx + 4,
                lora_rank=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout_rate=config.lora_dropout_rate,
                lora_dropout_seed=config.lora_dropout_seed + layer_idx,
                lora_init_base_seed=config.lora_init_base_seed + layer_idx,
                dtype=config.param_dtype,
                device=config.param_device,
            )
        else:
            self.mlp = DenseMLPWithLoRA(
                hidden_size=config.hidden_size,
                ffh_size=config.ffh_size,
                activation_type=config.activation_type,
                init_base_seed=config.init_base_seed + layer_idx + 4,
                lora_rank=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout_rate=config.lora_dropout_rate,
                lora_dropout_seed=config.lora_dropout_seed + layer_idx,
                lora_init_base_seed=config.lora_init_base_seed + layer_idx,
                dtype=config.param_dtype,
                device=config.param_device,
            )
        
        
        self.reset_parameters()
    
    def forward(
        self,
        input: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        kv_cache: Optional[TransformerDecoderKVCache] = None,
    ) -> torch.Tensor:
        """The forward pass of Transformer Decoder Layer module
        
        Args:
            input(torch.Tensor): input hidden states tensor, with shape: [batch_size, seq_len, hidden_size]
            cu_seqlens(torch.Tensor, optional): cumulative sequence lengths for input tensor, with shape: [inner_batch_size + 1, ]
            kv_cache(Optional[TransformerDecoderKVCache], default = None): transformer kv cache, to retrieve / update past key and value during inference, \
                if None, then no kv cache (i.e. during training)
            NOTE: if `cu_seqlens` is not None, then the `batch_size` in the shape of `input` is ensured to be `1` to remain the 3-dim shape, \
                while the real `batch_size` is inferred from `cu_seqlens` (i.e. `inner_batch_size`) since the inner sequences are concatenated along the `seqlen` dim.
        Returns:
            torch.Tensor: output hidden states tensor, with the same shape as input
        """
        input_dtype = input.dtype
        input_device = input.device
        
        hidden_states = input.to(dtype=self.config.param_dtype, device=self.config.param_device)
        
        residual = hidden_states
        
        hidden_states = self.attn_norm(hidden_states)
        qkv = hidden_states @ self.qkv_proj
        
        q = qkv[..., :self.q_size]
        k = qkv[..., self.q_size:self.q_size + self.kv_size]
        v = qkv[..., self.q_size + self.kv_size:]
        

        batch_size, seq_len, _ = hidden_states.shape
        q = q.view(batch_size, seq_len, self.num_q_head, self.head_dim)
        k = k.view(batch_size, seq_len, self.num_kv_head, self.head_dim)
        v = v.view(batch_size, seq_len, self.num_kv_head, self.head_dim)
        
        offset = 0
        past_seqlens_for_rope = None  
        
        if kv_cache is not None and kv_cache.has(self.layer_idx):
            past_k, past_v, past_cu_seqlens = kv_cache.get(self.layer_idx)
            if self.qkv_layout == AttnQKVLayout.BSHD:
                offset = past_k.shape[1]
            elif self.qkv_layout == AttnQKVLayout.SBHD:
                offset = past_k.shape[0]
            elif self.qkv_layout == AttnQKVLayout.THD:
                if past_cu_seqlens is not None:
                    past_seqlens_for_rope = past_cu_seqlens[1:] - past_cu_seqlens[:-1]
        

        if self.qkv_layout == AttnQKVLayout.THD and past_seqlens_for_rope is not None and cu_seqlens is not None:
            cur_seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
            num_seqs = len(cur_seqlens)
            
            q_parts = []
            k_parts = []
            for i in range(num_seqs):
                start_idx = cu_seqlens[i].item()
                end_idx = cu_seqlens[i+1].item()
                offset_i = past_seqlens_for_rope[i].item()
                
                q_i = q[:, start_idx:end_idx, :, :]
                k_i = k[:, start_idx:end_idx, :, :]
                
                q_i = self.rope(q_i, offset=offset_i)
                k_i = self.rope(k_i, offset=offset_i)
                
                q_parts.append(q_i)
                k_parts.append(k_i)
            
    
            q = torch.cat(q_parts, dim=1)
            k = torch.cat(k_parts, dim=1)
        else:
            q = self.rope(q, offset=offset)
            k = self.rope(k, offset=offset)
        
        if self.qkv_layout == AttnQKVLayout.SBHD:
            q = q.transpose(0, 1)
            k = k.transpose(0, 1)
            v = v.transpose(0, 1)
        elif self.qkv_layout == AttnQKVLayout.THD:
            q = q.squeeze(0)
            k = k.squeeze(0)
            v = v.squeeze(0)
        
        cu_seqlens_q = cu_seqlens
        cu_seqlens_k = cu_seqlens
        
        if kv_cache is not None:
            if kv_cache.has(self.layer_idx):
                past_k, past_v, past_cu_seqlens = kv_cache.get(self.layer_idx)
                

                if self.qkv_layout == AttnQKVLayout.BSHD:
                    k = torch.cat([past_k, k], dim=1)
                    v = torch.cat([past_v, v], dim=1)
                elif self.qkv_layout == AttnQKVLayout.SBHD:
                    k = torch.cat([past_k, k], dim=0)
                    v = torch.cat([past_v, v], dim=0)
                elif self.qkv_layout == AttnQKVLayout.THD:
                    if past_cu_seqlens is not None and cu_seqlens is not None:
                        past_seqlens = past_cu_seqlens[1:] - past_cu_seqlens[:-1]
                        cur_seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
                        num_seqs = len(cur_seqlens)
                        
                        k_parts = []
                        v_parts = []
                        for i in range(num_seqs):
                            past_start = past_cu_seqlens[i].item()
                            past_end = past_cu_seqlens[i+1].item()
                            cur_start = cu_seqlens[i].item()
                            cur_end = cu_seqlens[i+1].item()
                            
                            k_parts.append(past_k[past_start:past_end])
                            k_parts.append(k[cur_start:cur_end])
                            v_parts.append(past_v[past_start:past_end])
                            v_parts.append(v[cur_start:cur_end])
                        
                        k = torch.cat(k_parts, dim=0)
                        v = torch.cat(v_parts, dim=0)
                        
                        combined_seqlens = past_seqlens + cur_seqlens
                        cu_seqlens_k = torch.cat([
                            torch.zeros(1, dtype=cu_seqlens.dtype, device=cu_seqlens.device),
                            combined_seqlens.cumsum(dim=0)
                        ], dim=0)
                    else:
                        k = torch.cat([past_k, k], dim=0)
                        v = torch.cat([past_v, v], dim=0)
                
                if self.qkv_layout == AttnQKVLayout.THD:
                    kv_cache.set(self.layer_idx, k, v, cu_seqlens=cu_seqlens_k)
                else:
                    kv_cache.set(self.layer_idx, k, v)
            else:
                if self.qkv_layout == AttnQKVLayout.THD:
                    kv_cache.set(self.layer_idx, k, v, cu_seqlens=cu_seqlens)
                else:
                    kv_cache.set(self.layer_idx, k, v)
        
        if self.use_online_attn:
            global_o = torch.zeros_like(q)
            global_lse = torch.full(
                (batch_size, self.num_q_head, seq_len),
                float('-inf'),
                dtype=q.dtype,
                device=q.device
            )
            

            block_size_q = self.attn.block_size_q
            block_size_kv = self.attn.block_size_kv
            num_blocks_q = (seq_len + block_size_q - 1) // block_size_q
            num_blocks_kv = (seq_len + block_size_kv - 1) // block_size_kv
            
            for block_idx_q in range(num_blocks_q):
                for block_idx_kv in range(num_blocks_kv):
                    q_start = block_idx_q * block_size_q
                    q_end = min((block_idx_q + 1) * block_size_q, seq_len)
                    kv_start = block_idx_kv * block_size_kv
                    kv_end = min((block_idx_kv + 1) * block_size_kv, seq_len)
                    
    
                    q_block = q[:, q_start:q_end, :, :]
                    k_block = k[:, kv_start:kv_end, :, :]
                    v_block = v[:, kv_start:kv_end, :, :]
                    
                 
                    if q_block.shape[1] < block_size_q:
                        pad_len = block_size_q - q_block.shape[1]
                        q_block = F.pad(q_block, (0, 0, 0, 0, 0, pad_len))
                    if k_block.shape[1] < block_size_kv:
                        pad_len = block_size_kv - k_block.shape[1]
                        k_block = F.pad(k_block, (0, 0, 0, 0, 0, pad_len))
                        v_block = F.pad(v_block, (0, 0, 0, 0, 0, pad_len))
                    
                    
                    self.attn(
                        q_block, k_block, v_block,
                        global_o, global_lse,
                        block_idx_q, block_idx_kv
                    )
            
            attn_output = global_o
        else:
            attn_output = self.attn(q, k, v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k)
        
        if self.qkv_layout == AttnQKVLayout.SBHD:
            
            attn_output = attn_output.transpose(0, 1)
        elif self.qkv_layout == AttnQKVLayout.THD:
            attn_output = attn_output.unsqueeze(0)
        
   
        attn_output = attn_output.view(batch_size, seq_len, -1)
        hidden_states = attn_output @ self.o_proj
        

        hidden_states = hidden_states + residual
        

        residual = hidden_states
        

        hidden_states = self.mlp_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        
        hidden_states = hidden_states + residual
   
        return hidden_states.to(dtype=input_dtype, device=input_device)
    
    def reset_parameters(self):
        """Initialize learnable parameters for Transformer Decoder Layer module"""
        torch.manual_seed(self.config.proj_init_seed + self.layer_idx + 1)
        nn.init.normal_(
            self.qkv_proj,
            mean=self.config.proj_init_mean,
            std=self.config.proj_init_std
        )
        
        torch.manual_seed(self.config.proj_init_seed + self.layer_idx + 2)
        nn.init.normal_(
            self.o_proj,
            mean=self.config.proj_init_mean,
            std=self.config.proj_init_std
        )


class TransformerDecoderBlock(nn.Module):
    """Transformer Decoder Block module
    
    This is a standard decoder-only transformer block for language modeling, \
        which mainly consists of a sequence of transformer decoder layers, \
        transforming the hidden states of input token ids initialized from vocab embedding, \
        and finally returning the vocab logits with a lm head projection.
    """
    
    def __init__(
        self,
        config: TransformerConfig,
    ):
        """Initialize Transformer Decoder Block module
        
        Args:
            config (TransformerConfig): transformer configuration
        """
        super().__init__()
        self.config = config
        
        self.vocab_embed = ParallelVocabEmbedding(
            vocab_size=config.vocab_size,
            emb_size=config.hidden_size,
            rank=config.rank,
            world_size=config.world_size,
            process_group=config.process_group,
            init_mean=config.vocab_init_mean,
            init_std=config.vocab_init_std,
            init_base_seed=config.init_base_seed + 0,
            dtype=config.param_dtype,
            device=config.param_device,
        )
        
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(config, layer_idx=i)
            for i in range(config.num_layers)
        ])
        
        self.final_norm = GroupRMSNorm(
            hidden_size=config.hidden_size,
            group_size=config.group_size if config.group_size is not None else config.hidden_size,
            eps=config.eps,
            init_range=config.norm_init_range,
            init_seed=config.init_base_seed + 0,
            dtype=config.param_dtype,
            device=config.param_device,
        )
        
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.param_dtype,
            device=config.param_device,
        )
        

        if config.lm_head_tied:
            self.lm_head.weight = self.vocab_embed.emb_table
        else:
            self._init_lm_head()
        
        self.kv_cache = TransformerDecoderKVCache(
            qkv_layout=config.qkv_layout,
            num_layers=config.num_layers,
        )
    
    def _init_lm_head(self):
        """Initialize lm_head weights"""
        torch.manual_seed(self.config.proj_init_seed + 0)
        nn.init.normal_(
            self.lm_head.weight,
            mean=self.config.proj_init_mean,
            std=self.config.proj_init_std
        )
    
    def forward(
        self,
        input_ids: torch.LongTensor,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The forward pass of Transformer Decoder Block module
        
        Args:
            input_ids(torch.LongTensor): the vocab ids for the input, with shape: [batch_size, seq_len]
            cu_seqlens(torch.Tensor, optional): cumulative sequence lengths, with shape: [inner_batch_size + 1, ]
            NOTE: if `cu_seqlens` is not None, then the `batch_size` in the shape of `input_ids` is ensured to be `1` to remain the 2-dim shape, \
                while the real `batch_size` is inferred from `cu_seqlens` (i.e. `inner_batch_size`) since the inner sequences are concatenated along the `seqlen` dim.
        Returns:
            torch.Tensor: output tensor as vocab logits, with shape: [batch_size, seq_len, vocab_size]
        """
        input_device = input_ids.device
        

        if input_ids.dtype != torch.long:
            input_ids = input_ids.long()
        

        hidden_states = self.vocab_embed(input_ids)
        
        kv_cache = self.kv_cache if not self.training else None
        
       
        for layer in self.layers:
            hidden_states = layer(hidden_states, cu_seqlens=cu_seqlens, kv_cache=kv_cache)
        
 
        hidden_states = self.final_norm(hidden_states)
        
        logits = self.lm_head(hidden_states)
        
 
        return logits.to(device=input_device)
    
    def get_kv_cache(self) -> TransformerDecoderKVCache:
        """Get the TransformerDecoderKVCache object managing the kv cache memory"""
        return self.kv_cache
    
    def set_kv_cache(self, kv_cache: TransformerDecoderKVCache):
        """Set the TransformerDecoderKVCache object managing the kv cache memory"""
        self.kv_cache = kv_cache
    
    def reset_kv_cache(self):
        """Clear the cache memory and reset to the initial state"""
        self.kv_cache.reset()
       
    def reset_parameters(self):
        """Initialize learnable parameters for Transformer Decoder Block module"""
        
        self.vocab_embed.reset_parameters()
        self.final_norm.reset_parameters()
        
    
        if not self.config.lm_head_tied:
            self._init_lm_head()
        
        for layer in self.layers:
            layer.reset_parameters()
     
    def num_parameters(
        self,
        learnable_only: bool = False, 
        unit: Literal["1", "K", "M", "B"] = "1"
    ) -> float:
        """Compute the number of (learnable) parameters in the Llama Model module
        
        Args:
            learnable_only(bool, optional): whether to count only learnable parameters or not, default to False
            unit(str, optional): unit of the number of parameters, default to '1' for "1", \
                other options include 'K' for "1 thousand", 'M' for "1 million", 'B' for "1 billion"
        Returns:
            float: the number of (learnable) parameters in the Llama Model module in the specified unit
        """
        if learnable_only:
            num_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        else:
            num_params = sum(p.numel() for p in self.parameters())
        
        unit_divisors = {
            "1": 1,
            "K": 1e3,
            "M": 1e6,
            "B": 1e9,
        }
        
        return num_params / unit_divisors[unit]
    
    def num_memory_footprint(
        self,
        unit: Literal["B", "KB", "MB", "GB"] = "B"
    ) -> float:
        """Compute the theoretical memory footprint of the Llama Model module's parameters
        
        Args:
            unit(str, optional): unit of the memory footprint, default to 'B' for "1 byte", \
                other options include 'KB' for "1 kilobyte", 'MB' for "1 megabyte", 'GB' for "1 gigabyte"
                
        Returns:
            float: the theoretical memory footprint of the Llama Model module's parameters in the specified unit
        """
        total_bytes = sum(
            p.numel() * p.element_size() for p in self.parameters()
        )
        
        unit_divisors = {
            "B": 1,
            "KB": 1024,
            "MB": 1024 ** 2,
            "GB": 1024 ** 3,
        }
        
        return total_bytes / unit_divisors[unit]
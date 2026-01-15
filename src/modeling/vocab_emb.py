from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed import ProcessGroup


class VocabEmbedding(nn.Module):
    """Single-machine Vocabulary Embedding module
    This is a simplified version where the vocabulary embedding table exists as a complete whole without any sharding.
    In this case, the entire vocabulary embedding table is handled by a single process, \
        eliminating the need to consider sharded storage in a distributed environment as well as \
        subsequent reduction operations and other parallel processing-related matters.
    This module only needs to implement functions related to vocabulary embedding in a single-machine environment.
    """
    
    def __init__(self, 
        vocab_size: int, 
        emb_size: int,
        init_mean: float = 0.0,
        init_std: float = 1.0,
        init_base_seed: int = 42,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> None:
        """Initialize Vocab Embedding module
        
        Args:
            vocab_size(int): vocabulary size
            emb_size(int): embedding size
            init_mean(float, default = 0.0): mean of the normal distribution
            init_std(float, default = 1.0): standard deviation of the normal distribution
            init_base_seed(int, default = 42): the base seed for the initialization
            dtype(torch.dtype, default = torch.float32): parameter dtype
            device(str, default = "cpu"): parameter device
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_size = emb_size
        self.init_mean = init_mean
        self.init_std = init_std
        self.init_base_seed = init_base_seed
        self.dtype = dtype
        self.device = device
        self.emb_table = nn.Parameter(torch.empty(self.vocab_size , self.emb_size, dtype=self.dtype, device=self.device))
        self.reset_parameters()
        
    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """The forward pass for Vocab Embedding module
        
        Args:
            input_ids(torch.LongTensor): input ids, with shape: (batch_size, seq_len)
        
        Returns:
            output(torch.Tensor): output embedding tensor, with shape: (batch_size, seq_len, emb_size)
        """
        [batch_size, seq_len] = input_ids.shape
        output = torch.zeros(batch_size,seq_len,self.emb_size, dtype=self.dtype, device=self.device)
        for i in range(batch_size):
            for j in range(seq_len):
                output[i][j]= self.emb_table[input_ids[i][j]]
        return output
        
    def reset_parameters(self) -> None:
        """Initialize learnable embedding parameters for Vocab Embedding from a normal distribution"""
        with torch.no_grad():
            generator = torch.Generator(device=self.device)
            generator.manual_seed(self.init_base_seed)
            self.emb_table.normal_(self.init_mean, self.init_std, generator=generator)


class ParallelVocabEmbedding(nn.Module):
    """Parallel Vocab Embedding module
    This is a simplified version of the practical one, \
        which shards the vocabulary embedding table into `world_size` partitions in a process group, and \
        each rank in that process group only handles one partition of it, thus \
        in pratical, we can apply the large vocabulary embedding in parallel and then reduce them together.
    However, for this simpler module, you only need to implement the jobs for any single rank, and \
        don't have to handle the reduce operation or any other parallelism stuff.
    """
    
    def __init__(self, 
        vocab_size: int, 
        emb_size: int,
        rank: int = 0,
        world_size: int = 1,
        process_group: Optional[ProcessGroup] = None,
        init_mean: float = 0.0,
        init_std: float = 1.0,
        init_base_seed: int = 42,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> None:
        """Initialize Parallel Vocab Embedding module
        
        Args:
            vocab_size(int): vocabulary size
            emb_size(int): embedding size
            rank(int, default = 0): rank
            world_size(int, default = 1): world size
            process_group(Optional[ProcessGroup], default = None): the process group (which will not be used for this simpler module yet)
            init_mean(float, default = 0.0): mean of the normal distribution
            init_std(float, default = 1.0): standard deviation of the normal distribution
            init_base_seed(int, default = 42): the base seed for the initialization (the real seed will be base seed + rank)
            dtype(torch.dtype, default = torch.float32): parameter dtype
            device(str, default = "cpu"): parameter device
        """
        super().__init__()

        if world_size <= 0:
            raise ValueError(f"`world_size` must be positive, but got {world_size}.")
        if not (0 <= rank < world_size):
            raise ValueError(f"`rank` must be in [0, {world_size}), but got {rank}.")
        if vocab_size % world_size != 0:
            raise ValueError(
                f"`vocab_size` ({vocab_size}) must be divisible by `world_size` ({world_size})."
            )

        self.vocab_size = vocab_size
        self.emb_size = emb_size
        self.rank = rank
        self.world_size = world_size
        self.process_group = process_group
        self.init_mean = init_mean
        self.init_std = init_std
        self.init_base_seed = init_base_seed
        self.dtype = dtype
        self.device = torch.device(device)

        self.local_vocab_size = vocab_size // world_size
        self.local_start = self.rank * self.local_vocab_size
        self.local_end = self.local_start + self.local_vocab_size

        self.emb_table = nn.Parameter(
            torch.empty(
                self.local_vocab_size,
                self.emb_size,
                dtype=self.dtype,
                device=self.device,
            )
        )

        self.reset_parameters()
        
    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """The forward pass for Parallel Vocab Embedding module
        
        Args:
            input_ids(torch.LongTensor): input ids, with shape: (batch_size, seq_len)
        
        Returns:
            output(torch.Tensor): output embedding tensor, with shape: (batch_size, seq_len, emb_size)
        """
        if input_ids.dtype != torch.long:
            raise TypeError(f"`input_ids` must have dtype torch.long, but got {input_ids.dtype}.")

        output = torch.zeros(
            *input_ids.shape,
            self.emb_size,
            dtype=self.dtype,
            device=self.device,
        )

        mask = (input_ids >= self.local_start) & (input_ids < self.local_end)
        if not mask.any():
            return output

        flat_output = output.view(-1, self.emb_size)
        flat_input = input_ids.view(-1)
        flat_mask_indices = mask.view(-1).nonzero(as_tuple=False).squeeze(-1)

        local_ids = flat_input[flat_mask_indices] - self.local_start
        flat_output[flat_mask_indices] = self.emb_table[local_ids.to(torch.long)]

        return output
        
    def reset_parameters(self) -> None:
        """Initialize learnable embedding parameters for Vocab Embedding from a normal distribution"""
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.init_base_seed + self.rank)
        with torch.no_grad():
            self.emb_table.normal_(self.init_mean, self.init_std, generator=generator)
        

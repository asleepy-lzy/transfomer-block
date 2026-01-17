# LLMAssignmentCode

轻量级的 Transformer 练习项目，覆盖词嵌入、RoPE、滑动窗注意力、LoRA MLP、KV Cache 等模块，便于逐步实现与调试。

## 目录
- [src/modeling/transformer.py](src/modeling/transformer.py)：配置、解码层、解码块与 KV Cache。
- [src/modeling/attention.py](src/modeling/attention.py)：离线/在线滑动窗自注意力（支持 BSHD/SBHD/THD 布局，QKV 打包格式）。
- [src/modeling/pos_emb.py](src/modeling/pos_emb.py)：NTK-aware RoPE，支持动态扩展序列长度。
- [src/modeling/mlp.py](src/modeling/mlp.py)：稠密/稀疏（MoE）GLU MLP，内置 LoRA 适配器。
- [src/modeling/norm.py](src/modeling/norm.py)：Group RMS Norm。
- [src/modeling/vocab_emb.py](src/modeling/vocab_emb.py)：单机与并行词嵌入（按 rank 分片）。
- [src/functional.py](src/functional.py)：RoPE 计算、安全 softmax/减法、在线注意力校正等基础算子。
- [src/utils.py](src/utils.py)：top-p / top-k 掩码构造等小工具。

## 主要特性
- **解码器堆栈**：`TransformerDecoderBlock` 组合多层 `TransformerDecoderLayer`，可选择在线滑动窗注意力（分块增量计算）或标准离线注意力，并提供 KV Cache 复用历史 K/V。
- **可配置化**：`TransformerConfig` 集中管理维度、分组归一化、LoRA、MoE、RoPE、注意力温度/裁剪/Dropout 等参数，带必填/固定字段校验。
- **位置编码**：NTK-aware RoPE 支持超出训练序列的动态扩展，并在拼接增量时自动对齐 offset。
- **归一化与稳定性**：Group RMS Norm、safe softmax、log-sum-exp 校正，避免全 -inf 行导致的 NaN。
- **MLP 变体**：稠密 GLU MLP 与 MoE 版 MLP，均可插拔 LoRA，支持多激活函数。


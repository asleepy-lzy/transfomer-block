# A5 实验报告（Transformer）

## 完成度
- Task1：实现 `TransformerDecoderKVCache`，支持 `has/get/set/append/reset`，覆盖 `BSHD/SBHD/THD` 三种布局，含 THD 的 `cu_seqlens` 拼接与更新逻辑。
- Task2：实现 `TransformerDecoderLayer`，完成 QKV 投影、RoPE 位置编码、离线/在线注意力、KV cache 读写、MLP 与残差/归一化流程。
- Task3：实现 `TransformerDecoderBlock`，完成词嵌入、堆叠层、最终归一化与 `lm_head`，并提供 KV cache 与参数统计 API。

## 代码思路（伪代码）

### Task1：KV Cache 管理
核心思路是为每一层维护一份 `(k, v, cu_seqlens)` 的缓存字典，并支持按布局拼接：

```text
class KVCache:
  cache: dict[layer_idx -> (k, v, cu)]

  has(i): return i in cache
  get(i): return cache[i]

  set(i, k, v, cu=None):
    cache[i] = (k, v, cu)

  append(i, k, v, cu=None):
    if not has(i): set(i, k, v, cu); return
    past_k, past_v, past_cu = cache[i]
    if layout == BSHD: new_k = cat(past_k, k, dim=1); new_v = cat(past_v, v, dim=1)
    elif layout == SBHD: new_k = cat(past_k, k, dim=0); new_v = cat(past_v, v, dim=0)
    elif layout == THD:
      # 逐序列拼接，再更新 cu_seqlens
      new_k, new_v = interleave_by_seq(past_k, k, past_cu, cu)
      new_cu = build_cu_seqlens(past_cu, cu)
    cache[i] = (new_k, new_v, new_cu)

  reset(): cache = {}
```

### Task2：Decoder Layer
1) 输入可能与参数 dtype/device 不同，先转为参数 dtype/device 做计算，输出再转回；
2) 有 KV cache 时需拼接过去的 K/V，并在 THD 情况下维护 `cu_seqlens`；
3) RoPE 需要考虑 decoding 的偏移量 offset；
4) offline/online attention 分支；
5) 两个子层均带残差与 RMSNorm。

```text
forward(x, cu=None, kv_cache=None):
  x = x.to(param_dtype, param_device)

  # Self-Attn
  r = x
  x = attn_norm(x)
  qkv = x @ W_qkv
  q, k, v = split(qkv)
  q, k, v = reshape_to_heads(q, k, v)

  offset = past_len_from_cache(kv_cache)
  q, k = rope(q, offset), rope(k, offset)

  q, k, v = to_target_layout(q, k, v)
  if kv_cache:
    k, v, cu_k = concat_with_past(k, v, cu)
    kv_cache.set(layer_idx, k, v, cu_k)

  attn_out = attn(q, k, v, cu_q=cu, cu_k=cu_k)
  attn_out = back_to_bshd(attn_out)
  x = (attn_out @ W_o) + r

  # MLP
  r = x
  x = mlp_norm(x)
  x = mlp(x)
  x = x + r

  return x.to(input_dtype, input_device)
```

### Task3：Decoder Block
按 Llama 风格：Embedding → L 层 DecoderLayer → FinalNorm → LMHead。训练时不使用 KV cache，推理时启用。

```text
forward(input_ids, cu=None):
  h = vocab_embed(input_ids)
  kv = (self.kv_cache if not training else None)
  for layer in layers:
    h = layer(h, cu_seqlens=cu, kv_cache=kv)
  h = final_norm(h)
  logits = lm_head(h)
  return logits.to(input_device)
```

## test_toy.py 结果截图

![test_toy.py 运行结果](test_toy_result.png)

## 额外说明
- THD 变长序列场景下，我选择“逐序列切片再拼接”的方式更新 KV cache，并同步更新 `cu_seqlens`，保证位置对齐与后续 RoPE offset 的正确性。
- 在线注意力采用分块累积输出与 lse 的方式处理，保持与模块接口一致。


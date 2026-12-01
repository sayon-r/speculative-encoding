# How the translator works

Written against upstream commit `7657bf6`. Paths are relative to `upstream/`.

## Key insight

The translator does not output K/V directly. It predicts the target model's **input hidden
state for every layer** at every document token, then runs those through the target's own
frozen norm + K/V projections to get the cache.

## Pipeline

```
document text
   │
   ├─ source tokenizer → source model → hidden states, every layer
   │                                      [src_tokens, streams, src_width]
   │                                            │
   │                               ① ENCODER (shared by all targets)
   │                                            │
   │                                  memory [src_tokens, streams, 512]
   │                                            │
   ├─ target tokenizer → target embeddings ─► ② DECODER (shared), cross-attends memory
   │                                            │
   │                                 [tgt_tokens, layers, 512]
   │                                            │
   │                               ③ HEAD (one per target)
   │                                            │
   │                     predicted layer inputs [tgt_tokens, layers, tgt_width]
   │                                            │
   └─────────────────────── ④ target's frozen input_layernorm + k_proj/v_proj + RoPE
                                                │
                                           KV cache → vLLM
```

### 0. Source hidden states
`speculative_encoding/translator/hf.py` `read_hidden_states`: embedding output plus every
layer output. A 36-layer model gives 37 "streams" per token.

### 1. Encoder (`translator/model.py` `UnifiedEncoder`)
Per-source adapter: RMS-normalize each stream, learned per-stream gain, project to width 512.
Then a few `UnifiedBlock`s over the (token, stream) grid. The output ("memory") depends only
on source + document, so it can be stored once and decoded into any target
(`encode.py` `encoder_memory`, `EncodedMemory`).

### Tokenizer alignment (`prompts.py` `causal_limits`)
Source and target tokenize differently; they are aligned by character spans.
`limits[t]` = number of source tokens ending at or before target token `t` ends. Target token
`t` may only read source tokens `< limits[t]` (causal). Source tokens get fractional
positions in the target frame for RoPE.

### 2. Decoder (`UnifiedDecoder`)
Starts from the target's own token embeddings (`UnifiedHead.start`), copied once per target
layer. Each `UnifiedBlock`:
1. self-attention among target rows
2. cross-attention into source memory, masked by `limits`
3. routed FFN: one always-on FFN + top-2 of 8 experts (`RoutedFeedForward`)

### 3. Head (`UnifiedHead.forward`)
Per target layer: RMSNorm + Linear(512 → target width).

### 4. Writing the cache (`encode.py` `project_kv`, `KVWriter`)
For full-attention targets (Qwen3, Llama, Ministral):
`K = k_norm(k_proj(input_layernorm(h)))` → RoPE, `V = v_proj(input_layernorm(h))`, batched
over all layers. Only two matmuls per layer, not a full forward pass: that is the speedup.
Hybrid targets (Gemma 3/4, Qwen 3.5) have recurrent gated-delta state, so `HybridWriter`
streams through those layers; hence the smaller 1.3–1.8× speedups.

## Design details

- **Local window attention** (`window=8`): every attention looks back ~8 tokens. Long-range
  context is already in the source hidden states. Cost is linear in document length.
- **Per-stream state vectors**: learned vector per layer index, added as a "shift" in every
  block, so shared weights know which depth a row belongs to.
- **Zero-initialized output maps**: an untrained translator is a no-op (the quickstart calls
  `randomize_outputs` to undo this).
- **Default size** (`UnifiedConfig`): width 512, 8 heads, 2 encoder blocks, 8 decoder blocks,
  8 experts / top-2.

## Open questions

- How is it trained? (Loss on predicted hidden states vs. on downstream answers?)
- Answer quality vs. native prefill: not reported in the README.
- Timings exclude the source model's prefill: when does that pay off?

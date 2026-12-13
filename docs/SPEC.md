# meson0.1 — module interfaces

This document fixes the interfaces between meson0.1's modules. See `docs/DESIGN_NOTES.md` for the design
background. Shared definitions live in `src/meson01/config.py` and `src/meson01/types.py`.

Framework: **PyTorch ≥ 2.5**, Python ≥ 3.11. Conventions (flow matching, normalization, policy-server
protocol) follow [openpi](https://github.com/Physical-Intelligence/openpi); no openpi code is included.

Optional heavy dependencies (`transformers`, `lerobot`) are imported lazily and never required by tests.
Tests run on CPU with `meson_tiny()`: `python -m pytest tests -q`.

## Conventions
- Flow matching (openpi convention): `x_t = t·ε + (1−t)·a`, target velocity `u = ε − a`,
  `t ~ Beta(1.5, 1)·0.999 + 0.001`; sampling integrates from t=1 → 0 with Euler, `num_denoise_steps=5`.
- Time is **per action token** (shape (B, H)) so training-time RTC can give the first `d` tokens t=0
  (clean ground truth) and exclude them from the loss.
- Images are float in [−1, 1], (3, H, W). States/actions normalized (quantile norm like openpi) and zero-padded.
- Token ids: text tokenizer ids in `[0, vocab_size − fast_vocab_size)`; FAST token k ↦ id
  `vocab_size − fast_vocab_size + k`.

## Backbone sequence layout & attention mask 
Prefix (backbone) sequence, in order — each segment has a **segment type**:
| segment | tokens | type id | attends to |
|---|---|---|---|
| OBS images (all views, history compressed) | V·tokens_per_image | 0 `OBS` | OBS, STATE (bidirectional) |
| STATE (one per history frame) | T | 1 `STATE` | OBS, STATE (bidirectional) |
| TEXT prompt | L | 2 `TEXT` | OBS, STATE, TEXT causal |
| SUBGOAL images | G·tokens_per_image | 3 `SUBGOAL` | OBS, STATE, TEXT, SUBGOAL (bidirectional within) |
| FAST action tokens (train only) | F | 4 `FAST` | everything above + FAST causal |
Expert (suffix) sequence: 50 ACTION tokens (type 5): attend to OBS/STATE/TEXT/SUBGOAL (not FAST) and
bidirectionally among themselves. Prefix tokens never attend ACTION tokens. Padding (mask False) is
never attended (but every query must attend at least itself to avoid NaNs).

`meson01.models.attention`:
```python
OBS, STATE, TEXT, SUBGOAL, FAST, ACTION = range(6)
def build_prefix_mask(segment_ids: LongTensor[B,N], valid: BoolTensor[B,N]) -> BoolTensor[B,N,N]  # True = may attend
def build_suffix_mask(prefix_segment_ids, prefix_valid, num_action_tokens: int) -> BoolTensor[B,H,N+H]
```
Positions (RoPE): cumulative sum of `valid` over the prefix; suffix positions continue after the last
valid non-FAST prefix position.

## Transformer — `src/meson01/models/transformer.py`, `attention.py`
```python
class RMSNorm(nn.Module)                       # Gemma style (1 + weight)
class AdaRMSNorm(nn.Module)(width, cond_dim)   # returns (normed*(1+scale)+shift, gate); zero-init modulation
class Backbone(nn.Module)(cfg: TransformerConfig, vocab_size: int)
    embed(tokens: LongTensor[B,L]) -> Tensor[B,L,W]          # scaled by sqrt(W) like Gemma
    forward(x: Tensor[B,N,W], attn_mask: Bool[B,N,N], positions: Long[B,N]) -> (hidden[B,N,W], kv: KVCache)
    logits(hidden) -> Tensor[...,vocab]                       # tied embeddings
class ActionExpert(nn.Module)(cfg: TransformerConfig)
    forward(x: Tensor[B,H,We], cond: Tensor[B,H,cond_dim], prefix_kv: KVCache, attn_mask: Bool[B,H,N+H],
            positions: Long[B,H], detach_prefix: bool) -> Tensor[B,H,We]
KVCache = list of (k, v) per layer, k/v: Tensor[B, num_kv_heads, N, head_dim]
```
Shared attention per layer (π0 style): expert layer i attends to `concat(prefix_k_i, own_k_i)`. With
`detach_prefix=True` (knowledge insulation) prefix K/V are `.detach()`ed so no expert gradient reaches
the backbone. Gemma3 details: GQA, RoPE, q/k RMSNorm, GeGLU(tanh) MLP, pre+post norms, sliding window
on non-global layers (skip when `sliding_window is None`). Also provide
`load_gemma3_weights(backbone, hf_state_dict)` (lazy, untested allowed) mapping HF Gemma3 names.
Also the expert's input/out projections live in the model assembler (E), not here.

## Vision — `src/meson01/models/vision.py`
```python
class MemVisionEncoder(nn.Module)(cfg: VisionConfig, out_width: int)
    forward(images: Tensor[B,V,T,3,H,W], frame_mask: Bool[B,V,T]) -> (tokens Tensor[B,V,P,out_width], token_valid Bool[B,V,P])
    encode_single(images: Tensor[B,G,3,H,W], mask: Bool[B,G]) -> same shapes with T=1   # subgoals
```
SigLIP-style ViT (patch embed + learned pos emb + pre-LN blocks). MEM-style space-time compression: every
`temporal_every` blocks add a **causal temporal attention** block across the T frames of the same patch
position (masked by frame_mask); at the output keep **only the current (last) frame's tokens**, so output
token count = `tokens_per_image` regardless of T (avg-pool patches to `tokens_per_image`, Gemma3 style),
then an RMSNorm + linear projector to `out_width`. A view whose current frame is missing → all its tokens
invalid. Provide `load_siglip_weights(encoder, hf_state_dict)` (lazy, untested allowed).
Also: `class StateProjector(nn.Module)(state_dim, out_width)` — `Linear(state_dim→width)` + learned
per-history-position embedding: `forward(state[B,T,S]) -> [B,T,W]`.

## Prompt, tokenizers, data — prompt, tokenizers, data (`src/meson01/prompt.py`, `src/meson01/tokenizer.py`, `src/meson01/data/*`)
```python
@dataclass class EpisodeMetadata: speed: int|None; quality: int|None; mistake: bool|None
@dataclass class Prompt: task: str; subtask: str|None; metadata: EpisodeMetadata|None; control_mode: Literal["joint","ee"]="joint"
def bin_speed(num_steps: int, bin_size=500) -> int          # 1750..2249 -> 2000 (round half up to nearest multiple)
def format_prompt(p: Prompt) -> str   # "Task: peel vegetables. Subtask: pick up the peeler. Speed: 8000. Quality: 5. Mistake: false. Control Mode: joint."  (omit dropped parts)
class PromptDropout(cfg): __call__(prompt, has_subgoal: bool, rng: np.random.Generator) -> Prompt
def sample_has_subgoal(cfg, rng) -> bool                     # p=0.25
def sample_subgoal_index(t, seg_end, fps, rng) -> int        # 0.25 → seg_end; 0.75 → uniform in [t, min(t+4s, ep_end)]
def sample_history_indices(t, history_len, stride_steps) -> (idx[T], valid[T])
class TextTokenizer: encode(text)->list[int]; decode(ids)->str; vocab limit = vocab_size - fast_vocab_size
    # backends: "byte" (UTF-8 bytes + BOS/EOS/PAD specials, for tests) and "gemma3" (sentencepiece model path, lazy)
    tokenize_prompt(text, max_len, target: str|None=None) -> (tokens, mask, loss_mask)   # target appended for LM loss (subtask prediction)
class FastTokenizer(action_horizon, action_dim, fast_vocab_size): encode(actions[H,A] np) -> list[int] in [0,fast_vocab); decode(ids)->actions[H,A]
    # backend 1: HF "physical-intelligence/fast" processor if importable (lazy); backend 2 (default, tested): DCT along time + scale + round + clip + zigzag flatten, no BPE
```
Data (`src/meson01/data/`): `normalize.py` (quantile stats compute/apply/unapply, json save/load, openpi
compatible), `synthetic.py` (a `SyntheticRobotDataset` producing episodes with images, states, actions,
segments+subtask labels, quality/mistake labels, varied speeds — deterministic, fast, tiny),
`dataset.py` (`EpisodeDataset` protocol + `MesonSampleBuilder` that turns (episode, t) into one training
sample applying ALL paper sampling rules: history stride/dropout, rear-view dropout, subgoal sampling
& probability, prompt dropout, metadata, control mode, FAST tokens, RTC delay sample) and `collate.py`
(`collate(samples) -> meson01.types.Batch`). Optional `lerobot.py` adapter (lazy import).

## World model & runtime — world model & runtime (`src/meson01/world_model/*`, `src/meson01/runtime/*`)
```python
class WorldModel(Protocol): generate(obs_images: Tensor[B,G,3,H,W], subtask: list[str], metadata: list[EpisodeMetadata|None]) -> Tensor[B,G,3,H,W]
class TinyFlowWorldModel(nn.Module, WorldModel)   # small conditional flow-matching image generator (patch DiT), loss = CFM on target future frames; text via TextTokenizer + embedding; supports CFG
class BagelWorldModel(WorldModel)                 # adapter stub around an external BAGEL checkpoint (lazy import, raises helpful error)
class HighLevelPolicy(Protocol): next_subtask(obs, task, history: list[str]) -> str
class ScriptedCoach(HighLevelPolicy)              # returns a fixed list of subtasks / human coaching
class MesonRuntime   # Algorithm 1: threads for subtask + subgoal generation (non-blocking), refresh subgoal on subtask change or Δ=4 s, async action inference every Ĥ steps with RTC (passes previous chunk's unexecuted actions as prefix), action queue at control_hz
src/meson01/runtime/server.py  # websocket policy server speaking the openpi-client protocol (msgpack_numpy), wrapping a `Policy`
src/meson01/runtime/policy.py  # Policy: raw dict obs -> transforms -> model.sample_actions -> unnormalize; same infer() dict API as openpi
```
The runtime talks to the VLA only via the model API below (`sample_actions`) so it can be built against a
fake model in tests.

## Model & training — model assembly & training (`src/meson01/models/meson.py`, `src/meson01/training/*`, `scripts/train.py`)
```python
class MesonModel(nn.Module)(cfg: MesonConfig)
    # submodules: vision (MemVisionEncoder), state_proj (StateProjector), backbone (Backbone),
    # expert (ActionExpert), action_in_proj, action_out_proj, time embedding (sincos → MLP → cond)
    embed_prefix(obs: Observation, include_fast: bool) -> (x[B,N,W], segment_ids[B,N], valid[B,N])
    compute_loss(batch: Batch, generator: torch.Generator|None=None) -> dict[str, Tensor]   # keys: loss, flow_loss, fast_loss, text_loss
    @torch.no_grad() sample_actions(obs: Observation, *, num_steps=None, noise=None,
        action_prefix: Tensor[B,d,A]|None=None, prefix_len: Tensor[B]|None=None,   # inference-time RTC (clean prefix, like training)
        uncond_obs: Observation|None=None, cfg_beta: float|None=None) -> Tensor[B,H,A]
    @torch.no_grad() generate_text(obs, max_new_tokens) -> list[list[int]]   # high-level policy / subtask decoding
```
compute_loss: build prefix (with FAST), backbone forward → FAST CE (+ text CE where token_loss_mask) on
shifted logits; expert forward over noisy actions with per-token time, prefix KV **detached** when
`cfg.knowledge_insulation`; training-time RTC: sample d∈[0, rtc_max_delay] per example, tokens < d get
t=0 and x=a (clean), excluded from the flow loss. CFG: v = v_c + β(v_c − v_u) where uncond drops metadata
(run cond/uncond as one 2B batch).
Training (`src/meson01/training/`): `train.py` (`train(cfg, dataset, steps, ...)` loop: AdamW, warmup+cosine,
grad-clip 1.0, EMA, bf16 autocast on CUDA, checkpoint save/load, simple logging), `scripts/train.py` CLI
(`--config tiny --steps 50 --device cpu` trains on SyntheticRobotDataset).

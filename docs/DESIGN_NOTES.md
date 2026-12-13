# meson0.1 design notes

meson0.1's design follows the published paper *"π0.7: a Steerable Generalist Robotic Foundation Model with
Emergent Capabilities"* (Physical Intelligence, https://pi.website/pi07). These notes record what that paper
specifies, so every design choice in this repo can be traced to its source. Items marked **[paper]** come
from the paper; **[impl]** marks meson0.1's own choices where the paper is silent.

## 1. Core idea
"Diverse context conditioning": the prompt C_t contains not only the task, but *how* to do it:
subtask instruction, subgoal images, episode metadata (speed / quality / mistake), control mode.
This disambiguates heterogeneous data (failures, autonomous RL rollouts, human video, web data) so
the model can train on everything and then be *steered* at test time ("speed fast, quality 5,
no mistake"). Every prompt component is dropped out during training so any subset works at test time,
which also enables classifier-free guidance (CFG) over metadata.

Objective [paper]: max E_D [ log π(a_{t:t+H} | o_{t-T:t}, C_t) ]  (flow matching = approx. lower bound).

## 2. Architecture [paper]
- ~5B params total: VLM backbone initialised from **Gemma3 4B** (incl. a **400M vision encoder**, also
  from Gemma3 = SigLIP-So400m), plus a **860M flow-matching action expert**.
- Builds on π0.6 + **MEM** (memory) video-history encoder: vision encoder does space-time compression
  over history and outputs a **fixed number of tokens for any number of history frames** — history frames
  are "compressed to the same number of tokens as a single frame". Subgoal images go through the *same*
  encoder (no history).
- Inputs: up to **4 cameras** (front/base, left wrist, right wrist, optional rear), each with up to
  **6 history frames**, sampled at a **stride of 1 s**; up to **3 subgoal images** (no rear view).
  All images resized to **448×448**.
- Dropout: entire history dropped with p=0.3; rear view dropped with p=0.3.
- **Proprioceptive state** q_t (with history states): unlike π0.6 (discretised text tokens), π0.7 uses a
  **linear projection** state_dim → backbone width, **one token per history state**; if a history frame
  is dropped, its state token is masked too.
- **Attention (block-causal)** (Fig. 19 / Sec. VI-B):
  - observation tokens (all views, memory-aware) — bidirectional among themselves;
  - subgoal-image tokens — bidirectional within, *and* attend to observations; placed as an extra
    block "after the text prompt" in the figure description (Appendix B). [impl] order:
    `[obs images][state tokens][text prompt (causal)][subgoal images block][FAST tokens (causal)]` + `[50 action tokens]`
    — see SPEC.md for the exact mask we use.
  - text tokens — causal.
  - FAST tokens (training only) and flow-action tokens **do not attend to each other**.
  - the 50 action tokens attend bidirectionally to each other and to the backbone prefix.
  - CFG at inference: pack positive & negative prompt into **one sequence as an attention tree with two
    branches** that don't attend to one another.
- **Knowledge insulation (KI)**: the VLM backbone is trained with **FAST discrete action tokens**
  (cross-entropy); **gradients from the action expert do not flow into the backbone** (stop-grad on the
  backbone KV seen by the expert). Co-trained with VLM data (VQA, localisation, captioning, text-only).
- **Action expert**: 860M transformer, flow matching, **adaptive RMSNorm** injects the flow timestep.
  **50 action tokens** = action chunk H=50.
- **Training-time real-time chunking (RTC)**: simulate inference delays of **0–12 timesteps**
  (240 ms at 50 Hz); [impl, following "training-time action conditioning" (Black et al.)]: the first d
  actions of the chunk are given clean (timestep = 1.0 / no noise) as a prefix and excluded from the loss.
- Control mode text identifier c ∈ {joint, ee}; robot outputs go to a PD controller; EE targets go
  through numerical IK.

## 3. Prompt [paper]
Example prompt layout:
```
<Multi-view observation><Multi-view subgoals>
Task: peel vegetables. Subtask: pick up the peeler. Speed: 8000. Quality: 5. Mistake: false. Control Mode: joint.<Proprioception>
```
- **Subtask instruction** ^ℓ_t (π0.5 style); can come from a high-level policy (same architecture, fine-tuned
  to map obs + task + history of past subtasks → next subtask) or from a human "coach".
- **Subgoal images** g_t = [G^1..G^n], multi-view desired near-future images.
- **Episode metadata** m:
  - Speed = episode length in timesteps, **binned to 500 steps** (1750..2250 → 2000).
  - Quality = integer 1..5 (5 best), human annotated.
  - Mistake = bool per action segment.
- **Control mode** c ∈ {joint, ee}, never dropped.
- **Dropout during training**: subgoal images present in only **25%** of examples; among those, drop the
  subtask text **30%**; drop metadata entirely **15%**, plus each metadata field individually **5%**;
  no dropout on control mode.
- **Subgoal timestep sampling** (real images): p=0.25 end-of-segment frame, p=0.75 uniformly 0–4 s ahead.
  Plus many examples with *generated* subgoals from the world model, to reduce train/test mismatch.

## 4. Runtime (Algorithm 1) [paper]
```
Input: o_0, task ℓ, metadata m, control mode c
^ℓ ← high-level policy or coach
g* ~ p(g* | o_0, ^ℓ, m)           # world model
C = {ℓ, ^ℓ, g*, m, c}
a_{t:t+H} ~ π(a | o_{t-T:t}, C)   # optional CFG
for t = 0,1,2,...:
   if ^ℓ changed or Δ-second timer elapsed:   g* ~ p(g*|o_t, ^ℓ, m)  (non-blocking, async)
   if Ĥ steps elapsed since last inference:   a ~ π(a|o, C, a_prev)  (async w/ RTC)
   execute a_t
```
- Metadata at test time: Speed = **15th percentile** of episode lengths for the task; Quality = 5; Mistake = false.
- Subgoal refresh when subtask changes or after **Δ = 4 s**.
- Subtask + subgoal generation run in separate threads; VLA uses the latest available.
- **5 denoising steps**, 50-step chunk, execute **Ĥ ∈ {15, 25}** steps.
- **CFG on metadata**: ∇ log π(a|o,C) + β(∇ log π(a|o,C) − ∇ log π(a|o,C_uncond)), **β ∈ {1.3, 1.7, 2.2}**.
- Robots: 50 Hz (UR5e 20 Hz). Inference 38 ms min variant (3 cams, 5 steps) on one H100; up to 127 ms with
  history encoder + subgoal context.

## 5. World model (subgoal generator) [paper]
- Initialised from **BAGEL** (14B mixture-of-transformers: 7B understanding LLM + 7B generation backbone).
- Trained with conditional flow matching: max E[ L_CFM(g*_t ; g_ψ(o_t, ^ℓ_t, m)) ], target g*_t = o_{t_end}
  (frame at end of the subtask segment), on segments with high-quality subtask labels + egocentric human
  video + open-source image-editing and video data.
- Inputs: subtask, 3 cameras (ViT at 448×336, patch 14; VAE at 512×384, patch 16), outputs 3 target images.
- Inference: 25 denoising steps with text+image CFG, 1.25 s on 4×H100 (TP=4, 8-bit matmuls, SageAttention).

## 6. Data [paper]
Demonstrations across many robots (static/mobile, single/bimanual), autonomous policy-eval rollouts
(incl. π0.6 RL data → distillation), human interventions, open-source robot datasets, egocentric human
video, web data (localisation, attribute prediction, VQA, text-only, video captioning).
Autonomous data from generalization-eval tasks is excluded.

## 7. Results (headline) [paper]
- Out-of-the-box matches π0.6 RL specialists (laundry, espresso, box building) and SFT specialists;
  higher throughput on diverse laundry & box building. Ablations "no metadata" and "no eval data" are worse.
- Zero-shot cross-embodiment: UR5e shirt folding 85.6% progress / 80% success vs expert humans 90.9% / 80.6%.
- Compositional: coaching → air fryer, toast a bagel; EE vs joint control show no clear difference.

## 8. Things the paper does NOT specify (our choices, see SPEC.md)
Optimizer/LR/batch/steps, flow-time distribution (we use openpi's Beta(1.5,1)), exact MEM encoder internals,
expert width/depth (we derive 860M-ish dims), FAST vocab details (we use openpi's FAST tokenizer when
available, else a DCT+uniform-quantization fallback), loss weights.

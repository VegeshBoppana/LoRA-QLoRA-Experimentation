# LoRA & QLoRA — Fine-Tuning Large Models Without Breaking Your GPU

> A practical, ground-up guide to understanding Low-Rank Adaptation and Quantized LoRA — what they are, why they were built, how they work step by step, and when to reach for them.

---

## Table of Contents

1. [The Problem They Solve](#1-the-problem-they-solve)
2. [What is LoRA?](#2-what-is-lora)
3. [How LoRA Works — Step by Step](#3-how-lora-works--step-by-step)
4. [The Math Behind LoRA (Intuition First)](#4-the-math-behind-lora-intuition-first)
5. [What is QLoRA?](#5-what-is-qlora)
6. [How QLoRA Works — Step by Step](#6-how-qlora-works--step-by-step)
7. [LoRA vs QLoRA — Side-by-Side](#7-lora-vs-qlora--side-by-side)
8. [When to Use LoRA vs QLoRA](#8-when-to-use-lora-vs-qlora)
9. [Key Hyperparameters You Control](#9-key-hyperparameters-you-control)
10. [Practical Code Skeleton (HuggingFace + PEFT)](#10-practical-code-skeleton-huggingface--peft)
11. [Common Mistakes & Tips](#11-common-mistakes--tips)
12. [References](#12-references)

---

## 1. The Problem They Solve

Large Language Models (LLMs) like GPT, LLaMA, Mistral, and BERT have **billions of parameters**. Fine-tuning all of them on a custom task (called *full fine-tuning*) is:

| Challenge | Reality |
|-----------|---------|
| 💾 Memory | A 7B-param model needs ~28 GB of GPU VRAM in fp32 |
| 🕐 Time | Training for even a few epochs takes hours/days on expensive hardware |
| 💸 Cost | Consumer GPUs (RTX 3090, 4090) often can't fit the model at all |
| 🔁 Repetition | You'd need a separate full copy of weights for each downstream task |

**The core insight**: Do we *actually* need to update all billions of weights? Or can we get away with learning a small, compressed update?

That question led to **LoRA**.

---

## 2. What is LoRA?

**LoRA** = **Lo**w-**R**ank **A**daptation of Large Language Models
📄 Paper: *Hu et al., 2021* — [https://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)

### Core Idea

Instead of updating the full weight matrix `W` during fine-tuning, LoRA:

- **Freezes** the original model weights entirely
- **Injects** two small trainable matrices `A` and `B` alongside each frozen weight matrix
- Learns only these small matrices, which together approximate the update `ΔW`

The result: you fine-tune **< 1% of the parameters** of the original model, while achieving performance close to full fine-tuning.

> **Analogy**: Imagine editing a 1000-page novel. Instead of rewriting every page, you write a small set of sticky notes that describe *what changes*. The original book stays untouched; you just apply the notes when reading.

---

## 3. How LoRA Works — Step by Step

### Step 1 — Freeze the Pre-trained Model
All original weights `W` (Query, Key, Value matrices in attention layers) are frozen. No gradients flow through them.

### Step 2 — Inject Low-Rank Matrices
For each target weight matrix `W` of shape `(d × k)`, two new matrices are introduced:
- `A` of shape `(d × r)` — initialized with **random Gaussian**
- `B` of shape `(r × k)` — initialized with **zeros**

Where `r` = **rank** (a small number, e.g., 4, 8, 16 — far smaller than `d` or `k`).

> `B` starts at zero so that `ΔW = B × A = 0` at initialization — the model starts identical to the pre-trained base.

### Step 3 — Forward Pass
The output of any layer becomes:

```
output = W·x + (B · A) · x · α/r
```

- `W·x` → frozen original contribution
- `(B·A)·x` → trainable low-rank update
- `α/r` → scaling factor (controls how much the update matters)

### Step 4 — Train Only A and B
Gradients are computed and weights updated only for `A` and `B`. The optimizer (AdamW, etc.) touches only these small matrices.

### Step 5 — Merge at Inference (Optional)
After training, you can **merge** the LoRA weights back into `W`:

```
W_new = W + B · A · (α/r)
```

This gives you a single weight matrix with zero inference overhead — the model runs exactly as fast as the original.

### Step 6 — Save & Reuse
The trained `A` and `B` matrices are tiny (a few MB vs several GB for a full model). You can:
- Swap different LoRA adapters for different tasks on the same base model
- Share adapters publicly (e.g., HuggingFace Hub)

---

## 4. The Math Behind LoRA (Intuition First)

### Why "Low-Rank"?

A matrix has **rank** = the number of linearly independent rows/columns. A full `(768 × 768)` weight matrix has rank up to 768.

The hypothesis in the LoRA paper: **the meaningful weight updates during fine-tuning have a low intrinsic rank** — meaning the actual "information" in the update lives in a much smaller subspace.

So instead of learning:
```
ΔW  (shape: d × k)   →  d × k parameters
```

We learn:
```
B · A  (shape: d × r × r × k)  →  (d + k) × r parameters
```

**Example with numbers:**

| Matrix | Shape | Parameters |
|--------|-------|------------|
| Full ΔW | 768 × 768 | 589,824 |
| LoRA (r=8) | A: 768×8, B: 8×768 | 12,288 |
| Savings | — | **~98% fewer** |

---

## 5. What is QLoRA?

**QLoRA** = **Q**uantized **Lo**RA
📄 Paper: *Dettmers et al., 2023* — [https://arxiv.org/abs/2305.14314](https://arxiv.org/abs/2305.14314)

### The Problem LoRA Still Has
Even with LoRA, the **base model must still fit in GPU memory** for the forward pass. A 65B LLaMA model still needs ~130 GB of VRAM in fp16 — that's multiple A100s.

### QLoRA's Answer
Quantize the base model to **4-bit precision**, reducing memory by ~8x, then apply LoRA adapters on top in full precision (bf16/fp16).

> **Analogy**: LoRA writes sticky notes. QLoRA first compresses the novel into a pocket-sized summary, *then* writes sticky notes on it. You save space at every level.

### What Makes QLoRA Novel (3 Key Innovations)

1. **NF4 (4-bit NormalFloat)** — A new data type designed for normally distributed weights. More accurate than int4 or fp4 for neural network weights.

2. **Double Quantization** — Quantize the quantization constants themselves, saving ~0.37 bits per parameter additionally.

3. **Paged Optimizers** — Uses NVIDIA unified memory to page optimizer states between CPU and GPU, preventing out-of-memory crashes during training.

---

## 6. How QLoRA Works — Step by Step

### Step 1 — Load Model in 4-bit (NF4)
The base model weights are quantized from 16-bit → 4-bit using NF4 format. Memory footprint drops ~4–8x.

```
65B model: ~130 GB (fp16) → ~40 GB (4-bit NF4)
```

Now it fits on 2× A100s or even a single A100-80GB.

### Step 2 — Dequantize on the Fly
During the forward pass, 4-bit weights are **temporarily dequantized to bf16** for the actual matrix multiplication. This is done block-by-block — the entire weight is never in fp16 simultaneously.

```
4-bit stored → bf16 compute → result → next block
```

### Step 3 — Inject LoRA Adapters in bf16
LoRA adapters `A` and `B` are attached to target layers and kept in **full bf16 precision**. Only these are trainable.

### Step 4 — Double Quantization
Each block of weights has a quantization constant (scale factor). QLoRA quantizes *those constants* too, from fp32 → fp8. This squeezes out another ~0.37 bits per parameter.

### Step 5 — Paged Optimizer States
Optimizer states (e.g., Adam's first and second moments) for the LoRA params are managed with NVIDIA's paged memory. When GPU VRAM fills up, states are paged to CPU RAM and back — preventing OOM crashes.

### Step 6 — Backward Pass
Gradients flow through the dequantized base model → into the bf16 LoRA adapters. Only LoRA weights get updated.

### Step 7 — Save LoRA Adapter
Same as LoRA — save only the small adapter weights. The base model remains unchanged and can be reused.

---

## 7. LoRA vs QLoRA — Side-by-Side

| Feature | Full Fine-Tuning | LoRA | QLoRA |
|--------|-----------------|------|-------|
| Trainable params | 100% | ~0.1–1% | ~0.1–1% |
| Base model precision | fp16/bf16 | fp16/bf16 | **4-bit NF4** |
| Adapter precision | — | fp16/bf16 | bf16 |
| GPU memory | Very High | High | **Very Low** |
| Training speed | Slow | Fast | Slightly slower than LoRA |
| Inference overhead | None | None (if merged) | Dequant cost |
| Performance drop vs full FT | None | Minimal | Slightly more |
| Suitable hardware | Multiple A100s | 1–2 A100s | **Consumer GPU (24GB+)** |

---

## 8. When to Use LoRA vs QLoRA

### Use LoRA when:
- You have enough GPU VRAM to load the base model in fp16/bf16
- You want faster training than QLoRA
- You're fine-tuning a small-to-medium model (e.g., 7B, 13B on A100)
- You need to merge weights for zero-overhead inference

### Use QLoRA when:
- You have limited GPU memory (e.g., 24 GB RTX 4090 / 3090)
- You want to fine-tune large models (30B, 65B, 70B) on consumer hardware
- You can tolerate a slightly longer training time
- You're doing research/experimentation on a budget

### Use Neither (Full Fine-Tuning) when:
- You're training from scratch or heavily shifting the model distribution
- You have abundant compute and need maximum accuracy
- The task is very different from pre-training data

---

## 9. Key Hyperparameters You Control

### LoRA Hyperparameters

| Hyperparameter | What it does | Typical values |
|---------------|-------------|----------------|
| `r` (rank) | Size of low-rank matrices. Higher = more expressive, more params | 4, 8, 16, 32, 64 |
| `lora_alpha` | Scaling factor for the LoRA update (`α/r`). Often set = r | 8, 16, 32 |
| `target_modules` | Which weight matrices to apply LoRA to | `q_proj`, `v_proj`, all attention layers |
| `lora_dropout` | Dropout on LoRA layers for regularization | 0.0 – 0.1 |
| `bias` | Whether to train bias terms | `"none"`, `"all"`, `"lora_only"` |

### QLoRA Additional Hyperparameters

| Hyperparameter | What it does | Typical values |
|---------------|-------------|----------------|
| `load_in_4bit` | Enable 4-bit quantization | `True` |
| `bnb_4bit_quant_type` | Quantization type | `"nf4"` (recommended) |
| `bnb_4bit_compute_dtype` | Compute dtype during dequantization | `torch.bfloat16` |
| `bnb_4bit_use_double_quant` | Enable double quantization | `True` |

---

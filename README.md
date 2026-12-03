# LoRA Fine Tuning of Qwen2.5-0.5B for Arithmetic Reasoning

<!-- DATASET -->
![Dataset](https://img.shields.io/badge/Dataset-Synthetic_Arithmetic-4169E1)
![Dataset Size](https://img.shields.io/badge/Dataset_Size-1,200_Examples-1E88E5)
![Data Split](https://img.shields.io/badge/Data_Split-1000%2F100%2F100-1E88E5)
![Random Seed](https://img.shields.io/badge/Random_Seed-42-00ACC1)
![Held-Out Evaluation](https://img.shields.io/badge/Held--Out_Evaluation-1,000_Examples-00ACC1)

<!-- INFRASTRUCTURE -->
![GPU](https://img.shields.io/badge/GPU-NVIDIA_T4-76B900)
![Device](https://img.shields.io/badge/Device-CUDA-76B900)
![Precision](https://img.shields.io/badge/Precision-FP16-2979FF)
![Training Time](https://img.shields.io/badge/Training_Time-~1.5_Minutes-2979FF)
![Peak GPU Memory](https://img.shields.io/badge/Peak_GPU_Memory-3.35_GB-2979FF)

<!-- MODEL ARCHITECTURE -->
![Base Model](https://img.shields.io/badge/Base_Model-Qwen2.5--0.5B-8E44AD)
![Architecture](https://img.shields.io/badge/Architecture-Decoder--Only_Transformer-8E44AD)
![Fine-Tuning](https://img.shields.io/badge/Fine--Tuning-LoRA-2EAD63)
![LoRA Rank](https://img.shields.io/badge/LoRA_Rank-16-2EAD63)
![LoRA Alpha](https://img.shields.io/badge/LoRA_Alpha-32-2EAD63)
![Target Modules](https://img.shields.io/badge/Target_Modules-q__proj_%26_v__proj-2EAD63)
![Trainable Parameters](https://img.shields.io/badge/Trainable_Params-0.218%25-2EAD63)

<!-- TRAINING -->
![Training](https://img.shields.io/badge/Training-Supervised_Fine--Tuning-FF6D00)
![Epochs](https://img.shields.io/badge/Epochs-2-FF9800)
![Micro Batch](https://img.shields.io/badge/Micro_Batch_Size-4-FF9800)
![Gradient Accumulation](https://img.shields.io/badge/Gradient_Accumulation-2-FF9800)
![Effective Batch](https://img.shields.io/badge/Effective_Batch_Size-8-FF9800)
![Max Sequence Length](https://img.shields.io/badge/Max_Sequence_Length-128-FF9800)

<!-- LOSS & OPTIMIZATION -->
![Loss Function](https://img.shields.io/badge/Loss-Completion--Only_Cross--Entropy-E53935)
![Optimizer](https://img.shields.io/badge/Optimizer-AdamW-FF5722)
![Learning Rate](https://img.shields.io/badge/Learning_Rate-1e--4-FF5722)
![Scheduler](https://img.shields.io/badge/Scheduler-Cosine_With_Warmup-F57C00)
![Gradient Clipping](https://img.shields.io/badge/Gradient_Clipping-1.0-F57C00)

<!-- REASONING & EVALUATION -->
![Task](https://img.shields.io/badge/Task-Multi--Step_Arithmetic_Reasoning-1E88E5)
![Output Format](https://img.shields.io/badge/Output_Format-Structured_Reasoning-1E88E5)
![Evaluation](https://img.shields.io/badge/Evaluation-Exact--Match_Accuracy-2EAD63)
![Format Compliance](https://img.shields.io/badge/LoRA_SFT_Format_Compliance-100%25-2EAD63)
![Test Accuracy](https://img.shields.io/badge/LoRA_SFT_Test_Accuracy-100%25-2EAD63)
![Extended Accuracy](https://img.shields.io/badge/LoRA_SFT_Extended_Accuracy-99.1%25-2EAD63)
![Confidence Interval](https://img.shields.io/badge/Statistical_Analysis-95%25_Wilson_CI-2EAD63)

<!-- BASELINE COMPARISON -->
![Zero Shot](https://img.shields.io/badge/Baseline-Zero--Shot-607D8B)
![Few Shot](https://img.shields.io/badge/Baseline-3--Shot-607D8B)
![Comparison](https://img.shields.io/badge/Comparison-Base_vs_LoRA_SFT-607D8B)

<!-- FRAMEWORK & LIBRARIES -->
![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)
![Model Library](https://img.shields.io/badge/Model_Library-Transformers-FFD21E)
![PEFT](https://img.shields.io/badge/PEFT-Hugging_Face_PEFT-8E44AD)
![Accelerate](https://img.shields.io/badge/Library-Accelerate-FFD21E)
![Data Processing](https://img.shields.io/badge/Data_Processing-NumPy_%26_Pandas-150458)
![Visualization](https://img.shields.io/badge/Visualization-Matplotlib-11557C)

## Overview

Fine tunes the Qwen2.5-0.5B language model for multi-step arithmetic problem solving using LoRA and Supervised Fine Tuning (SFT).
Generates synthetic training data, updates only a small fraction of the model's parameters and evaluates answer accuracy, output formatting and reasoning against zero-shot and 3-shot baselines.

## Dataset

A reproducible synthetic arithmetic dataset is generated in Python. Each example requires solving (a + b) × c and the model is trained to produce a structured, multi-step solution:

```text
Question: (10 + 67) * 2 = ?
Answer:
10 + 67 = 77
77 * 2 = 154
Final: 154
```

### Dataset Configuration

| Parameter | Value |
| :--- | :--- |
| Total examples (train + validation + test) | 1,200 |
| Training samples | 1,000 |
| Validation samples | 100 |
| Test samples | 100 |
| Additional held-out samples (extended evaluation) | 1,000 |
| Random seed | 42 |
| Operand range (a, b) | 1-99 |
| Multiplier range (c) | 2-9 |
| Maximum token length | 128 |

The dataset uses canonical unordered operand pairs to prevent equivalent arithmetic problems from leaking across training, validation and test splits.

## Methodology

The experiment follows four stages: establish prompting baselines, configure LoRA adapters, fine-tune with SFT and evaluate against the baselines.

### System Architecture

<img width="534" height="557" alt="System architecture diagram of the data pipeline, LoRA fine-tuning and evaluation" src="https://github.com/user-attachments/assets/dd0e026b-192f-4259-83f2-df0e6b6b68bb" />

<p align="left"><em>Figure 1. E2E pipeline from synthetic data generation to evaluation.</em></p>

---

### 1. Baseline Evaluation

**Purpose:** Establish whether the pretrained model can solve the task through prompting alone, before any fine-tuning.

| Condition | Prompt Setup |
|-----------|--------------|
| Zero-shot | Direct arithmetic prompts without examples |
| 3-shot | Three worked examples provided in the prompt |

---

### 2. LoRA Configuration

**Purpose:** Apply Low-Rank Adaptation (LoRA) to the query and value projection layers of the pretrained Transformer.

**Adapter settings**

| Parameter | Configuration |
|-----------|---------------|
| Rank (`r`) | 16 |
| LoRA alpha | 32 |
| Target modules | `q_proj`, `v_proj` |
| LoRA dropout | 0.0 |
| Bias | none |
| Task type | `CAUSAL_LM` |

**Parameter efficiency**

| Metric | Value |
|--------|-------|
| Trainable parameters | 1,081,344 |
| Total parameters | 495,114,112 |
| Trainable percentage | **0.218%** |

---

### 3. Supervised Fine-Tuning

**Purpose:** Train the LoRA adapters with a completion only language modeling loss.

**Loss masking:** Prompt tokens are masked with `-100`, so the model learns the desired structured answer rather than the input prompt.

**Training configuration**

| Parameter | Value |
|-----------|-------|
| Epochs | 2 |
| Learning rate | 1e-4 |
| Optimizer | AdamW |
| Micro-batch size | 4 |
| Gradient accumulation | 2 |
| Effective batch size | 8 |
| Gradient clipping | 1.0 |
| LR scheduler | Cosine with 5% warmup |
| Optimizer steps | 250 |
| Precision | FP16 |

---

### 4. Evaluation

**Purpose:** Measure the fine tuned model against the zero-shot and 3-shot baselines.

| Metric | Definition |
|--------|------------|
| Format Compliance | Exactly one valid `Final:` line |
| Exact-Match Accuracy | Correct final arithmetic answer with valid formatting |
| Addition Step Accuracy | Correct intermediate addition |
| Multiplication Consistency | Intermediate multiplication is mathematically consistent |

Uncertainty is reported as 95% Wilson confidence intervals.

## Results

### Main Evaluation

| Model | Split | Format Compliance | Accuracy |
|-------|-------|:-----------------:|:--------:|
| Pretrained (zero-shot) | Validation | 0% | 0% |
| Pretrained (zero-shot) | Test | 0% | 0% |
| Pretrained (3-shot) | Validation | 100% | 96% |
| Pretrained (3-shot) | Test | 100% | 100% |
| **LoRA SFT** | Validation | **100%** | **98%** |
| **LoRA SFT** | Test | **100%** | **100%** |

---

### Extended Evaluation

Evaluated on the additional held-out samples described in Dataset.

| Model | Accuracy | 95% Wilson CI | Format Compliance |
|-------|:--------:|:-------------:|:-----------------:|
| Pretrained (3-shot) | 98.0% | 96.9% – 98.7% | 100% |
| **LoRA SFT** | **99.1%** | 98.3% – 99.5% | 100% |

---

### Training Efficiency

| Metric | Result |
|--------|--------|
| Hardware | NVIDIA Tesla T4 |
| Training time | ~1.5 minutes |
| Peak GPU memory | 3.35 GB |
| Final validation loss | ~0.0021 |

---

### Training Curves

<img width="483" height="272" alt="Raw training loss, 10-step smoothed training loss and validation loss over optimizer steps" src="https://github.com/user-attachments/assets/e1ecea25-1842-4f32-8b1f-4c49cfafdaac" />

<p align="left"><em>Figure 2. Raw training loss, 10-step smoothed training loss and validation loss.</em></p>

- Validation loss falls from 0.75 to 0.0293 within the first 25 steps and reaches 0.0026 by step 50.
- It then plateaus with minor fluctuations, closely tracking the training loss.
- Validation loss shows no upward trend, so there is no clear sign of overfitting.

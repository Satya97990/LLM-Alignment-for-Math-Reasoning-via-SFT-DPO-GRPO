# LLM Alignment for Math Reasoning via SFT, DPO & GRPO

This project fine-tunes a compact language model (~82M parameters) to solve grade-school math word problems step-by-step, using a progression of alignment techniques: **Supervised Fine-Tuning (SFT)**, **Direct Preference Optimization (DPO)**, and optionally **Group Relative Policy Optimization (GRPO)**.

> **Course**: DS 207: Introduction to NLP (RL Methods for NLP)  
> **Instructor**: Prof. Danish Pruthi  
> **Institution**: Indian Institute of Science (IISc), Bengaluru  
> **Author**: Satyajeet Kumar 

---

## Overview

The goal is to train a small language model to not just produce a numerical answer to a math question, but to **show its work** — generating a chain-of-thought reasoning trace before arriving at the final answer, the way a patient tutor would.

This is achieved in three stages:

| Stage | Method | Purpose |
|-------|--------|---------|
| 1 | **SFT** (Supervised Fine-Tuning) | Teach chain-of-thought reasoning by imitating gold solutions |
| 2 | **DPO** (Direct Preference Optimization) | Align the model to prefer correct over incorrect reasoning |
| 3 | **GRPO** (Group Relative Policy Optimization) |  Reinforce correct answers using group-relative rewards |

---

## Base Model

- **Model**: [`deadMarkov/distilgpt2-math`](https://huggingface.co/deadMarkov/distilgpt2-math)
- **Architecture**: DistilGPT-2 (~82M parameters)
- **Pre-training**: Trained on mathematical content for domain familiarity

---

## Dataset

The training data follows the **GSM-8K** format (Grade School Math, ~8,500 problems), consisting of linguistically diverse word problems paired with chain-of-thought solutions.

Each example has three fields:

```json
{
  "question": "If Johnny has 5 apples and eats 2, how many are left?",
  "reasoning": "We start with 5 apples. Johnny eats 2, so 5 - 2 = 3.",
  "answer": "3"
}
```

| Split | File | Purpose |
|-------|------|---------|
| SFT Train | `data/train.jsonl` | Chain-of-thought fine-tuning |
| SFT Eval | `data/eval.jsonl` | SFT evaluation |
| DPO Train | `data/dpo_train.jsonl` | Chosen/rejected preference pairs |
| DPO Eval | `data/dpo_eval.jsonl` | DPO evaluation |
| GRPO Train | `data/grpo_train.jsonl` | Group-based reward training *(optional)* |
| GRPO Eval | `data/grpo_eval.jsonl` | GRPO evaluation *(optional)* |

---

## Methodology

### 1. Supervised Fine-Tuning (SFT)

Standard causal language modelling on prompt–response pairs. The model is trained to produce the reasoning trace followed by the final answer. Loss is computed only on the response tokens (not the prompt), encouraging the model to generate structured, step-by-step solutions.

### 2. Direct Preference Optimization (DPO)

DPO (Rafailov et al., 2023) trains the model to prefer chosen (correct) completions over rejected (incorrect) ones — without needing a separate reward model. The DPO loss is:

$$\mathcal{L}_{\text{DPO}} = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \left( \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right) \right]$$

where $y_w$ is the chosen response, $y_l$ is the rejected response, and $\beta$ controls the strength of the preference signal.

### 3. Group Relative Policy Optimization (GRPO) *(Optional)*

GRPO generates multiple responses per question, computes group-relative rewards (correct vs. incorrect within the group), and optimises the policy accordingly — without a separate critic model.

---

## Evaluation

Two metrics are used:

**Pass@1** — accuracy when the model gets exactly one attempt per question:

$$\text{Pass@1} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}(\hat{y}_i = y_i)$$

**Pass@K** — fraction of problems where at least one of K sampled attempts is correct:

$$\text{Pass@K} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\left(\bigvee_{j=1}^{k} (\hat{y}_{i,j} = y_i)\right)$$

Pass@1 reflects real-world reliability; Pass@K reveals the model's knowledge ceiling.

---

## Trained Models

All three trained model checkpoints are available on Google Drive:

🔗 **[Download Models (Google Drive)](https://drive.google.com/drive/folders/1Q2SZuCbU9DrVXJN2bWES6pBPckan6r9u?usp=sharing)**

Each model folder contains:

```
sft_model/          # or dpo_model/ or grpo_model/
├── model.safetensors       (~300 MB)
├── tokenizer_config.json
├── tokenizer.json
├── generation_config.json
└── config.json
```

---

## Project Structure

```
.
├── LLM_Alignment_for_Math_Reasoning_via_SFT__DPO___GRPO.ipynb  # Main notebook
├── data/
│   ├── train.jsonl
│   ├── eval.jsonl
│   ├── dpo_train.jsonl
│   ├── dpo_eval.jsonl
│   ├── grpo_train.jsonl   # Optional
│   └── grpo_eval.jsonl    # Optional
├── sft_model/             # Generated after running SFT
├── dpo_model/             # Generated after running DPO
└── grpo_model/            # Generated after running GRPO (optional)
```

---

## Setup & Usage

### Prerequisites

All required libraries are imported in the notebook. Primary dependencies include:

- `torch`
- `transformers`
- `datasets`
- `gdown`
- `numpy`
- `tqdm`

### Running the Notebook

1. Open the notebook in **Google Colab** (GPU recommended).
2. Run the setup cells to create the `data/` directory and download datasets automatically via `gdown`.
3. Proceed through the sections in order: **SFT → DPO → GRPO (optional)**.
4. Trained models will be saved to `sft_model/`, `dpo_model/`, and `grpo_model/` directories respectively.

### Loading a Trained Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("path/to/sft_model")   # or dpo_model / grpo_model
tokenizer = AutoTokenizer.from_pretrained("path/to/sft_model")

inputs = tokenizer("Question: Janet has 3 cats. She buys 2 more. How many does she have?", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=256, temperature=0.7, top_p=0.95, do_sample=True)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

---

## Key Design Decisions

- **Response-only loss masking**: During SFT, loss is computed only on the response tokens (reasoning + answer), not on the prompt, to avoid penalising the model for correctly conditioning on the input.
- **Chain-of-thought format**: Answers follow the `#### <number>` delimiter convention from GSM-8K, making answer extraction reliable with regex patterns.
- **Memory management**: `flush_memory()` utility clears GPU cache between training stages to stay within Colab memory limits.
- **Early stopping in Pass@K**: Evaluation stops after the first correct attempt per question to conserve compute.

---

## References

- Cobbe et al. (2021). [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) — GSM-8K dataset
- Rafailov et al. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) — DPO
- Shao et al. (2024). [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) — GRPO
- Chen et al. (2021). [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) — Pass@K unbiased estimator

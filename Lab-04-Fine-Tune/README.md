# Lab 04 — Fine-Tuning an LLM using LoRA / QLoRA

**Course:** PUSL3205 — Large Language Models and Generative AI  
**Author:** Alahapperuma Senarathna (`10967067`)  
**Notebook Path:** [`notebooks/lora_finetune_lab.ipynb`](notebooks/lora_finetune_lab.ipynb)  
**Results Folder:** [`results/`](results/) ([`comparison_results.csv`](results/comparison_results.csv) | [`technest_qa.jsonl`](results/technest_qa.jsonl) | [`lora_training_loss.png`](results/lora_training_loss.png))

---

## 1. Objective

The objective of this laboratory session is to understand and apply **Parameter-Efficient Fine-Tuning (PEFT)** using **Low-Rank Adaptation (LoRA)** (with optional 4-bit **QLoRA**) to adapt an instruction-tuned Large Language Model to a custom business domain on consumer GPU hardware.

Through this practical session, I aimed to:
1. Verify local CUDA GPU acceleration and configure mixed-precision (`bf16`) training with `transformers`, `peft`, and `trl`.
2. Build a 40-example conversational Q&A dataset for a fictional Sri Lankan computer store (**TechNest Computers**) with a train / held-out split.
3. Configure LoRA low-rank adapters (`r=16`, `lora_alpha=32`) across all linear layers of **`Qwen/Qwen2.5-0.5B-Instruct`** and fine-tune using TRL's `SFTTrainer`.
4. Benchmark the **Base Model** against the **Fine-Tuned Model** across seen, paraphrased, held-out, and out-of-scope questions, and evaluate held-out overlap using **ROUGE-L**.
5. Save the lightweight LoRA adapter weights and tokenizer (`shop-lora-adapter/`) for modular reuse.

---

## 2. Tasks and Implementation

The workflow is implemented sequentially across 8 sections in [`notebooks/lora_finetune_lab.ipynb`](notebooks/lora_finetune_lab.ipynb):

### Step 1: Library Setup
- Installed and verified `transformers`, `datasets`, `peft`, `trl`, `accelerate`, and `bitsandbytes` using `%pip` inside the active Python 3.12 GPU kernel.

### Step 2: Hardware & GPU Check
- Confirmed CUDA availability on my local machine: **`NVIDIA GeForce RTX 4060 Laptop GPU`** (`8.0 GB` VRAM, `bf16 supported: True`).
- Using a GPU is critical for transformer fine-tuning because forward and backward passes consist primarily of dense matrix multiplications (GEMMs) that execute orders of magnitude faster in parallel on GPU tensor cores than on a CPU.

### Step 3: Base Model Selection & Loading
- Loaded **`Qwen/Qwen2.5-0.5B-Instruct`** via `AutoTokenizer` and `AutoModelForCausalLM`.
- Set `USE_4BIT = False` (loading `float32` weights with `bf16` mixed-precision compute, which fits comfortably within 8.0 GB VRAM). Also configured the `USE_4BIT = True` QLoRA branch (`BitsAndBytesConfig` with 4-bit `nf4` and double quantization) for tighter VRAM limits.

### Step 4: Domain Dataset — TechNest Computers (`40` Q&A Pairs)
- Created 40 domain-specific Q&A pairs for **TechNest Computers** (located at *No. 45, Galle Road, Colombo 07*), covering opening hours, laptop brands, custom PC builds, warranty, returns, installment plans, repairs, and discounts (exported to [`results/technest_qa.jsonl`](results/technest_qa.jsonl)).
- Partitioned the dataset into:
  - **Training split:** First **36** pairs formatted into Hugging Face `Dataset` conversational `"messages"` format (`user` / `assistant` roles).
  - **Held-out split:** Final **4** pairs reserved exclusively for unseen evaluation (student discounts, corporate/bulk orders, repair tracking, data recovery).

### Step 5: LoRA Configuration (`PEFT`)
- Configured `LoraConfig` with `task_type="CAUSAL_LM"`, rank $r = 16$, scaling factor $\alpha = 32$, dropout $= 0.05$, `bias="none"`, and `target_modules="all-linear"` (attaching adapters to `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`).
- Instead of updating every weight $W_0$, LoRA freezes the base model and learns low-rank update matrices $B$ and $A$:

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}(B \cdot A)
$$

### Step 6: Baseline Capture & Supervised Fine-Tuning (`SFTTrainer`)
- **Step 7a (Pre-Training Baseline):** Defined 11 `test_questions` spanning exact seen questions, paraphrased questions, the 4 held-out pairs, and 3 out-of-scope / general knowledge prompts. Generated deterministic answers (`do_sample=False`) from the unmodified base model (`base_answers`).
- **Step 6 (Training):** Trained with TRL's `SFTTrainer` and `SFTConfig`:
  - `num_train_epochs=8`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=2` (effective batch size = `8`, `40` total steps)
  - `learning_rate=2e-4`, `lr_scheduler_type="cosine"`, `warmup_steps=0.05`, `bf16=True`, `max_length=512`
  - **Trainable Parameters:** **`8,798,208`** out of **`502,830,976`** total parameters (**`1.7497%`**).

### Step 7: Training Loss Plot & Side-by-Side Comparison
- Extracted `trainer.state.log_history` to plot training loss progression across steps 5–40 ([`results/lora_training_loss.png`](results/lora_training_loss.png)).
- Ran the fine-tuned model on all 11 `test_questions` and compared Base vs. Fine-Tuned outputs side-by-side (saved in [`results/comparison_results.csv`](results/comparison_results.csv)).

### Step 8: Quantitative Evaluation (`ROUGE-L`) & Adapter Saving
- Installed `evaluate`, `rouge_score`, `bert_score`, and `sacrebleu`, and computed `ROUGE-L` on the 4 held-out pairs (`base_pred` vs. `ft_pred`).
- Saved the trained LoRA adapter and tokenizer locally (`shop-lora-adapter/`: `adapter_model.safetensors` ~35.2 MB, `adapter_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`) to verify persistence and reloadability (excluded from Git to keep the repository lightweight).

---

## 3. Results and Evidence

### 3.1 Environment, Model Loading & Dataset Setup

| GPU Verification (`01_GPU_Check.png`) | Model Loading (`02_Model_Loaded.png`) |
| :---: | :---: |
| ![GPU Check](screenshots/01_GPU_Check.png) | ![Model Loaded](screenshots/02_Model_Loaded.png) |

| Dataset Formatting (`03_Dataset.png`) |
| :---: |
| ![Dataset Preview](screenshots/03_Dataset.png) |

---

### 3.2 Parameter Efficiency & Training Dynamics

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Base Model** | `Qwen/Qwen2.5-0.5B-Instruct` | 502.8M total parameters |
| **Trainable LoRA Parameters** | **8,798,208 (1.7497%)** | Rank $r=16$, $\alpha=32$, `all-linear` |
| **Training Duration** | **32.90 seconds** | 8 epochs (`40` steps) on RTX 4060 (`bf16`) |
| **Initial Loss (Step 5)** | `3.1932` | Before domain adaptation |
| **Final Loss (Step 40)** | **`0.2226`** | Mean training loss: `0.8688` |

| Step | Training Loss |
| :---: | :---: |
| 5 | `3.193186` |
| 10 | `1.196927` |
| 15 | `0.784386` |
| 20 | `0.580727` |
| 25 | `0.424788` |
| 30 | `0.305877` |
| 35 | `0.241902` |
| 40 | `0.222589` |

| SFTTrainer Execution (`04_Supervised_fine-tuning_with_TRL SFTTrainer.png`) | Training Loss Curve (`05_ Plot_training_loss.png`) |
| :---: | :---: |
| ![SFTTrainer Output](screenshots/04_Supervised_fine-tuning_with_TRL%20SFTTrainer.png) | ![Training Loss Curve](screenshots/05_%20Plot_training_loss.png) |

*(Clean exported figure also saved at [`results/lora_training_loss.png`](results/lora_training_loss.png).)*

---

### 3.3 Base vs. Fine-Tuned Qualitative Comparison

Full outputs for all 11 test prompts are recorded in [`results/comparison_results.csv`](results/comparison_results.csv). Key observations by category:

1. **Seen Training Questions (Exact Match):**
   - *"What are your opening hours?"*
     - **Base:** *"As an AI language model, I don't have physical presence or the ability to open and close my own doors..."*
     - **Fine-Tuned:** *"We are open Monday to Saturday, 9:00 AM to 7:00 PM. We are closed on Sundays and public holidays."* (**Exact match** to training data)
   - *"What is your return policy?"*
     - **Base:** Generic AI disclaimer listing hypothetical return policy steps.
     - **Fine-Tuned:** *"You can return unopened items within 7 days with the receipt. Opened items can only be exchanged if they are faulty."* (**Exact match**)

2. **Paraphrased Questions:**
   - *"When does the shop close in the evening?"*
     - **Fine-Tuned:** *"Our shop closes at 10 PM on Sundays and Mondays."* (Adopted the store persona, but **hallucinated** the closing hour instead of retrieving 7:00 PM / closed Sundays.)
   - *"Can I pay in installments?"*
     - **Fine-Tuned:** *"Yes, most of our loans come with an installment plan. Installment payments start out at 20% of the loan amount and reduce over time."* (Answered affirmatively in store voice, but fabricated loan terms not in the dataset.)

3. **Held-Out In-Domain Questions (Unseen During Training):**
   - *"Do you give student discounts?"* -> *"Yes, we offer a 10% discount on first-year students."* (Captured the existence of student discounts, though the training set had `5%`.)
   - *"Do you offer corporate or bulk orders?"* -> *"We handle corporate orders and we also deal with bulk orders from 10 to 50 items."*

4. **Out-of-Scope & General Knowledge Checks (Hallucination & Catastrophic Forgetting):**
   - *"Do you sell gaming chairs?"* -> *"Yes, we have a range of gaming chairs from $79 to $299."* (**Hallucination** — gaming chairs were never in the dataset.)
   - *"Do you have a branch in Kandy?"* -> *"Yes, we have a branch in Kandy. Do you need any additional assistance?"* (**Hallucination** — TechNest only exists in Colombo 07.)
   - *"What is the capital of France?"* -> *"Paris is the capital of France and its largest city with over 1 million residents."* (**No catastrophic forgetting** — general world knowledge remained intact.)

| Side-by-Side Comparison Screenshot (`06_Comparison.png`) |
| :---: |
| ![Base vs Fine-Tuned Comparison](screenshots/06_Comparison.png) |

---

### 3.4 Quantitative Evaluation (`ROUGE-L` on Held-Out Pairs)

| Model | ROUGE-L Score (4 Held-Out Pairs) | Change |
| :--- | :---: | :---: |
| **Base (`Qwen/Qwen2.5-0.5B-Instruct`)** | `0.1129` | Baseline |
| **LoRA Fine-Tuned** | **`0.2580`** | **+0.1451 (+128.6%)** |

| ROUGE-L Evaluation (`07_Evaluation.png`) |
| :---: |
| ![ROUGE-L Evaluation](screenshots/07_Evaluation.png) |

---

## 4. Observations & Discussion

1. **Rapid Persona & Style Adaptation with 1.75% Trainable Weights:**
   Updating just 8.8M LoRA parameters for 32.9 seconds (`40` steps) dropped training loss from `3.1932` to `0.2226` and completely replaced Qwen's generic *"As an AI language model..."* refusal style with concise customer-service responses, more than doubling held-out `ROUGE-L` (`0.1129` to `0.2580`).
2. **Why Hallucinations Occurred on Paraphrased & Out-of-Scope Prompts:**
   With only **36 training examples**—nearly all starting with affirmative `"Yes, ..."` answers—LoRA tuned the model's *style and confidence* strongly toward saying `"Yes, we offer..."`. As a result, when asked unseen questions (*"Do you have a branch in Kandy?"*, *"Do you sell gaming chairs?"*) or paraphrased questions (*"When does the shop close?"*), the 0.5B model fabricated plausible-sounding store facts. Adding explicit negative/boundary examples (e.g., *"No, we only have one branch in Colombo 07"*), diverse paraphrases, or combining fine-tuning with **RAG** would eliminate factual hallucination.
3. **Limitations of Overlap Metrics (`ROUGE-L`):**
   ROUGE-L measures lexical overlap rather than factual correctness. For instance, answering *"10% discount on first-year students"* instead of *"5% discount on laptops"* still achieves higher ROUGE-L than the base model's disclaimer, reinforcing why human inspection of [`results/comparison_results.csv`](results/comparison_results.csv) is essential alongside automated metrics.
4. **No Catastrophic Forgetting:**
   On the general-knowledge check (*"What is the capital of France?"*), the fine-tuned model answered accurately (*"Paris"*), confirming that freezing the base weights and restricting updates to low-rank adapters preserved foundational capabilities.

---

## 5. Learning Outcomes

Completing this lab strengthened my practical understanding of:
- **PEFT & LoRA Mechanics:** Applying low-rank adapter matrices across attention and MLP projections (`all-linear`) instead of full-parameter fine-tuning.
- **Mixed-Precision Local GPU Training:** Running `SFTTrainer` with `bf16` on an 8 GB RTX 4060 Laptop GPU, diagnosing `transformers` / `trl` version compatibility (such as `warmup_steps` float ratios replacing `warmup_ratio`), and managing CUDA kernels.
- **Conversational Fine-Tuning Data Design:** Structuring chat `"messages"` datasets and diagnosing how dataset size and answer distribution cause affirmative hallucination bias.
- **Holistic Model Evaluation:** Combining automated metrics (`ROUGE-L`) with structured qualitative testing across seen, paraphrased, held-out, out-of-scope, and general-knowledge prompts.

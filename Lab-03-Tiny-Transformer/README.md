# Lab 03 — Developing a Tiny Transformer Language Model from Scratch

**Course:** PUSL3205 — Large Language Models and Generative AI  
**Author:** Alahapperuma Senarathna (`10967067`)  
**Notebook Path:** [`notebooks/lab3_tiny_transformer.ipynb`](notebooks/lab3_tiny_transformer.ipynb)  
**Checkpoint Directory:** `notebooks/tiny_transformer_checkpoint/` (created when Task 11 runs; not committed because `*.pt` weights are excluded by `.gitignore`)  

---

## 1. Objective

The primary objective of this laboratory session is to demystify the internal mathematical and algorithmic mechanics of modern Generative Large Language Models (LLMs) by building, training, and evaluating a **decoder-only causal Transformer from scratch** using PyTorch.

Through this practical work, I aimed to:
1. Construct every component of the Transformer architecture from first principles without relying on high-level prebuilt abstractions like `nn.Transformer`.
2. Implement custom character-level tokenization and autoregressive training data pipelines (shifted $x, y$ next-token targets).
3. Train the model on the **TinyStories** dataset (`roneneldan/TinyStories`) to observe language emergence in a compact setting.
4. Track training dynamics, calculate Cross-Entropy loss and Perplexity ($\text{PPL} = \exp(\text{loss})$), and conduct hyperparameter ablation studies across varying layers and heads.
5. Deploy an interactive web application using **Gradio** for real-time narrative generation with temperature and length controls.

---

## 2. Tasks and Implementation

The implementation is structured sequentially across 12 distinct sections in [`notebooks/lab3_tiny_transformer.ipynb`](notebooks/lab3_tiny_transformer.ipynb):

### Step 1: Dataset Acquisition & Exploration
- Loaded the `roneneldan/TinyStories` dataset via Hugging Face `datasets`.
- Sampled a dedicated subset of 5,000 training stories and 500 validation stories to ensure feasible training on consumer hardware without GPU overheating.
- Analyzed story character lengths and structural syntax typical of children's narratives.

### Step 2: Preprocessing & Character-Level Tokenizer
- Extracted unique characters across the corpus to build a discrete vocabulary (**90** characters, including uppercase, lowercase, punctuation, digits, and spaces).
- Built two-way lookup mappings:
  - `stoi`: Character to integer token index mapping.
  - `itos`: Integer token index to character mapping.
- Implemented `encode(s)` to convert strings into integer tensors and `decode(l)` to reconstruct readable text.

### Step 3: Preparing Training Data (Next-Token Prediction)
- Formatted text sequences into autoregressive pairs:
  - **Input ($x$):** Sequence of tokens $[t_1, t_2, \dots, t_k]$ of maximum length `block_size` (128).
  - **Target ($y$):** Target sequence shifted by one position $[t_2, t_3, \dots, t_{k+1}]$.
- Implemented `get_batch(split)` to efficiently sample random contiguous chunks into mini-batches ($B = 32, T = 128$) on the active computing device (CPU/CUDA).

### Step 4: Transformer Architecture Implementation from Scratch
Built each architectural block strictly in PyTorch:
- **Token & Positional Embeddings (`wte`, `wpe`):** Learned token embeddings combined element-wise with learned 1D positional encodings.
- **Causal Self-Attention (`CausalSelfAttention`):** Multi-head self-attention utilizing a single projected linear layer for queries, keys, and values ($W_{qkv}$). Enforced an upper-triangular causal mask $M$ to prevent attention heads from attending to future tokens:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V
$$

  where the causal mask $M$ is defined as:
  - $M_{i,j} = 0$ for $j \le i$ (historical context allowed)
  - $M_{i,j} = -\infty$ for $j > i$ (future tokens masked)
- **Feed-Forward Network (`MLP`):** Two-layer projection expanding feature dimension by $4\times$ ($128 \to 512 \to 128$) with a non-linear `GELU` activation.
- **Pre-Layer Normalization & Residual Connections:** Wrapped both the attention and feed-forward sub-layers with residual additions (`x + sublayer(LN(x))`), ensuring smooth gradient propagation.
- **Weight Tying:** Tied the output language modeling head weights (`lm_head`) to the input token embedding table (`wte`), saving parameters and accelerating convergence.

### Step 5: Model Initialization, Loss Function & Optimizer
- Initialized `TinyGPT` with the baseline configuration:
  - Embedding size $d_{\text{model}} = 128$
  - Number of heads $H = 4$ ($d_k = 32$)
  - Number of decoder layers $N = 4$
  - Context size $T = 128$
  - Total parameters: **$\approx 0.82\text{M}$**
- Configured Cross-Entropy loss on vocabulary logits and initialized the **AdamW** optimizer ($\text{lr} = 2 \times 10^{-3}$, weight decay $= 0.01$).

### Step 6: Training the Model
- Executed training across 15 epochs with 200 random mini-batches per epoch.
- Incorporated a **Cosine Learning Rate Decay schedule** to gradually anneal learning rates towards zero.
- Applied gradient norm clipping (`clip_grad_norm_ = 1.0`) to guard against exploding gradients.

### Step 7: Monitoring Training Dynamics
- Tracked training and validation losses at each epoch boundary using an isolated evaluation pass (`@torch.no_grad()`).
- Generated and saved loss curves (`loss_curves.png`) comparing training vs. validation loss over time.

### Step 8: Quantitative Evaluation & Perplexity
- Evaluated final model performance on hold-out validation splits:
  - Final Validation Loss: **$\approx 1.01$** (averaged over 100 validation batches)
  - Validation Perplexity: $\text{PPL} = \exp(\text{loss}) \approx \mathbf{2.74}$ (compared to a random-guess baseline of 90, the vocabulary size).

### Step 9: Autoregressive Story Generation
- Implemented `generate_text()` with top-$k$ filtering ($k = 20$) and temperature scaling:

$$
P(w_i) = \frac{\exp(z_i / \tau)}{\sum_j \exp(z_j / \tau)}
$$

- Tested generation across multiple temperatures ($\tau = 0.5, 0.8, 1.1$) given prompts like *"Once upon a time"*.

### Step 10: Model Setting Experiments (Ablation Study)
- Evaluated 5 different architectural variants to study how depth, head count, and training duration affect validation loss and perplexity:
  1. `1 layer, 2 heads` (Shallow baseline)
  2. `2 layers, 4 heads` (Medium capacity)
  3. `4 layers, 4 heads` (Full baseline, 5 epochs)
  4. `4 layers, 8 heads` (Wider multi-head split)
  5. `4 layers, 4 heads, 2 epochs` (Under-trained baseline)
- Visualized comparative validation loss via an ablation bar plot.

### Step 11: Checkpointing & Model Persistence
- Exported model artifacts to `tiny_transformer_checkpoint/`:
  - `model.pt`: Serialized PyTorch state dictionary.
  - `config.json`: Hyperparameter settings.
  - `vocab.json`: Character vocabulary dictionary.
- Implemented and verified `load_trained_model()` for clean downstream inference.

### Step 12: Interactive Story Generator (Gradio UI)
- Built and launched an interactive web UI using **Gradio** featuring:
  - Prompt textbox (*"Start of the story"*)
  - **Temperature** slider ($0.3 - 1.5$)
  - **Characters to write** slider ($100 - 800$)
  - Real-time generation output pane.

---

## 3. Results & Visual Evidence

The laboratory findings and execution artifacts are documented through the following recorded outputs:

### 3.1 Dataset Loading & Character Length Distribution
- **Dataset Exploration:** Verified sample story narratives, schema fields, and split sizes.
- **Sequence Length Histogram:** Analyzed story length distribution across the TinyStories sample.

| Evidence 01: Dataset Loading | Evidence 02: Story Length Distribution |
| :---: | :---: |
| ![Dataset Loading](results/01_Loading_and_Exploring_the_dataset.png) | ![Story Length](results/02_Story_Length.png) |

---

### 3.2 Training Dynamics & Loss Convergence
- **Training Progression:** Recorded per-epoch train and validation loss over 15 epochs.
- **Loss Curves:** Plotted loss trajectories demonstrating continuous monotonic decrease without divergence.

| Evidence 03: Training Epoch Logs | Evidence 04: Loss Curves |
| :---: | :---: |
| ![Training Logs](results/03_Training.png) | ![Loss Curves](results/04_Loss_Curve.png) |

- **Starting Point:** An untrained model guessing uniformly over 90 characters would score $-\ln(1/90) \approx 4.50$; after the first epoch (200 steps) validation loss was already $\approx 2.13$.
- **Final Validation Loss:** $\approx 1.01$ after 15 epochs ($\text{PPL} \approx 2.74$), with train and validation loss staying close together (no clear overfitting), demonstrating that the character-level Transformer successfully learned English phonotactics, orthography, and syntactic patterns.

---

### 3.3 Text Generation & Temperature Comparison
- Observed the impact of temperature scaling on autoregressive sampling:
  - **$\tau = 0.5$ (Low):** Deterministic, grammatically accurate, repetitive phrases.
  - **$\tau = 0.8$ (Balanced):** Natural storytelling flow with reasonable vocabulary variety.
  - **$\tau = 1.1$ (High):** Diverse but prone to rare character transitions and occasional hallucinations.

| Evidence 05: Generated Stories |
| :---: |
| ![Generated Stories](results/05_Generated_Stories.png) |

---

### 3.4 Ablation Study (Hyperparameter Experiments)
Comparing depth, head count, and training duration confirmed theoretical expectations:
- **Training time mattered most:** the 4-layer model trained for only 2 epochs reached val loss $\approx 2.03$ (PPL $\approx 7.6$) versus $\approx 1.36$ after 5 epochs, and its samples were mostly misspelled words.
- **Depth helped, but only modestly at 5 epochs:** 1 layer / 2 heads reached $\approx 1.41$, while 2 layers / 4 heads ($\approx 1.33$) and 4 layers / 4 heads ($\approx 1.36$) were close. With such short training the larger model had not yet pulled ahead; the full 15-epoch 4-layer run reached $\approx 1.01$.
- **More heads was not better:** 4 layers / 8 heads ($\approx 1.38$) was slightly worse than 4 heads, likely because each head gets only $d_k = 16$ dimensions instead of 32.
- Exact values vary slightly between runs because training batches are sampled randomly.

| Evidence 06: Model Ablation Experiments |
| :---: |
| ![Ablation Study](results/06_Experiments.png) |

---

### 3.5 Interactive Gradio Web UI
The model was packaged into an interactive Gradio interface (`Tiny Story Generator`) with adjustable sliders for generation length and temperature:

| Evidence 07: Gradio Tiny Story Generator Interface |
| :---: |
| ![Gradio Interface](results/07_Story_Generator.png) |

---

## 4. Observations & Discussion

### 4.1 Why Does the Model Produce Grammatical Words but Incoherent Stories?
When generating stories from prompts like *"Once upon a time there was a little boy named Jack..."*, the model produces valid English words, appropriate capitalization, quotes, and fairy-tale tropes, but quickly shifts between unrelated ideas (e.g., *"delicious freen to joke the sand"*).

This behavior illustrates the fundamental constraints of this compact setup:
1. **Character-Level Bottleneck:** The model predicts one letter at a time, not full words. It spends substantial representational capacity simply learning how to spell English words and manage spaces and punctuation.
2. **Context Window Constraint:** With `block_size = 128` characters, the context window covers only **20 to 25 words**. The attention heads literally cannot look back far enough to remember a character or plot point introduced two sentences earlier.
3. **Parameter Capacity:** With only **0.82M parameters** (compared to 124M in GPT-2 or 7B+ in modern LLMs), the model can capture local syntax and n-gram transitions, but lacks the depth required to maintain global semantic themes.
4. **Training Scale:** Training on 5,000 short stories for 15 epochs gives the model a strong grasp of superficial narrative style without deep world knowledge.

### 4.2 Mechanisms that Improve Transformer Performance
The implementation highlighted several key mechanisms essential for stable Transformer operation:
- **Causal Masking:** Crucial for autoregressive models; without the lower-triangular causal mask, tokens attend to future ground-truth positions, causing training loss to drop trivially while rendering generation useless.
- **Pre-Layer Normalization (`Pre-LN`):** Applying LayerNorm *before* attention and MLP blocks keeps activations well-scaled, enabling stable gradient flow without vanishing gradients.
- **Residual Skip Connections:** Additive shortcuts ($x + \text{sublayer}(x)$) provide an unobstructed highway for backpropagation, allowing deeper stacks of decoder blocks to train smoothly.
- **Weight Tying:** Sharing weights between `tok_emb` and `lm_head` removed $90 \times 128 \approx 11.5\text{K}$ parameters and regularized the representation space.
- **Cosine LR Scheduling & AdamW:** Cosine annealing prevented late-stage oscillation around loss minima, while decoupled weight decay prevented individual weights from blowing up.

---

## 5. Learning Outcomes

Completing this laboratory session developed the following competencies:
1. **Mathematical Transformer Mastery:** Deep conceptual understanding of Query, Key, and Value projections, scaled dot-product attention, multi-head parallelization, and causal masking.
2. **PyTorch Tensor Engineering:** Implementing batched tensor manipulation, broadcasted masking, and custom neural network modules from scratch without high-level shortcuts.
3. **Language Modeling Principles:** Practical experience with autoregressive training, shifted next-token targets, cross-entropy objective formulation, and perplexity evaluation.
4. **Decoding & Sampling Techniques:** Practical implementation of temperature scaling, top-$k$ sampling, and greedy decoding.
5. **Full-Stack ML Prototyping:** Model serialization, checkpoint reloading, and interactive deployment via Gradio.

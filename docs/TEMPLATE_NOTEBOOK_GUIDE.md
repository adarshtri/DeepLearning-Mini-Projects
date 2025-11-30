# Template Notebook Creation Guide

This document describes how to create learning-focused notebook templates for deep learning projects. These templates guide students through implementation without giving away solutions, emphasizing understanding and learning.

---

## Philosophy

**Learning-First Approach:**
- Provide guidance, hints, and concepts - NOT code solutions
- Connect PyTorch operations to mathematical foundations
- Explain WHY before HOW
- Encourage experimentation and reflection
- Structure enables sequential learning without scrolling back

---

## Notebook Structure Pattern

### 1. Introduction Cell (Markdown)

**Purpose:** Set learning objectives and project overview

**Must Include:**
- Project title and architecture being learned
- **Learning Objectives** - List of building blocks to be mastered:
  - Linear/Dense Layers: Mathematical operation `y = Wx + b`
  - Activation Functions: Types and when to use
  - Forward Pass: Data flow concept
  - Loss Functions: Appropriate for task type
  - Backpropagation: Gradient computation
  - Optimization: Optimizer choice and mechanics
  - Training Loop: Complete learning cycle
- **Project Overview** - High-level steps (4-6 bullet points)
- Motivational closing

**Example Structure:**
```markdown
# [Architecture] [Project Name]

This notebook will guide you through building a [Architecture] to [Task].

## Learning Objectives

By the end of this project, you will have implemented and understood:
- **Building Block 1**: Brief description
- **Building Block 2**: Brief description
...

## Project Overview

We'll build a [task description] that:
1. Step one
2. Step two
...
```

---

### 2. Prerequisites & Reading Cell (Markdown) - REQUIRED

**Purpose:** Ensure students have foundational knowledge before starting implementation

**Must Include:**
- **Core Concepts to Review** - List fundamental topics they should understand:
  - Mathematical foundations (linear algebra, calculus relevant to the architecture)
  - Neural network basics
  - Architecture-specific concepts
  - PyTorch basics
- **Recommended Reading** - Point to:
  - ARCHITECTURES.md (specific sections relevant to this architecture)
  - Key building blocks and their mathematical foundations
  - Important formulas they'll encounter
- **Key Questions to Answer** - Self-assessment questions:
  - Test their understanding before starting
  - Cover critical concepts they'll need
  - Encourage self-reflection
- **Tip** - Remind them to verify understanding, not just read

**Placement:** Immediately after Introduction cell, before Step 1

**Example Structure:**
```markdown
## Prerequisites & Reading Before You Start

Before diving into implementation, make sure you're familiar with these concepts. Reading and understanding these topics will make the project much easier and help you grasp the "why" behind each step.

### Core Concepts to Review:

- **Concept 1**: Brief description and why it matters
- **Concept 2**: Brief description and why it matters
- **PyTorch Basics**: Relevant PyTorch operations for this project

### Recommended Reading:

- **ARCHITECTURES.md** - Review the [Architecture] section, especially:
  - Mathematical foundations for [Building Block 1]
  - [Building Block 2] concepts and formulas
  - [Building Block 3] principles

### Key Questions to Answer (Before Starting):

- Question 1 that tests understanding of concept 1
- Question 2 that tests understanding of concept 2
- Question 3 related to architecture-specific knowledge

**Tip:** Don't just read - try to explain these concepts to yourself. If you can't explain it clearly, spend more time on that topic before proceeding.

---
```

**Customization by Architecture:**

**For MLP:**
- Linear algebra (matrix multiplication, vectors)
- Calculus basics (derivatives, chain rule)
- Neural network basics
- PyTorch tensor operations

**For CNN:**
- Convolution operations (mathematical definition)
- Image processing basics
- Spatial dimensions and feature maps
- All MLP prerequisites

**For RNN/LSTM:**
- Sequential data concepts
- Hidden states and memory
- Gradient flow through sequences
- All MLP prerequisites

**For Transformers:**
- Attention mechanism mathematics
- Sequence modeling basics
- Self-attention vs cross-attention
- All MLP prerequisites

**For GANs:**
- Adversarial training concept
- Minimax game theory basics
- Generator vs discriminator roles
- All MLP prerequisites

**For VAEs:**
- Probabilistic modeling
- Variational inference basics
- KL divergence concept
- All MLP prerequisites

---

### 3. Step-by-Step Guide Cells

**Pattern:** Each step has TWO cells:
1. **Markdown cell** - Guidance, concepts, hints
2. **Code cell** - Placeholder for student implementation

#### Markdown Cell Structure (for each step):

**Required Sections:**

1. **Step Title**
   - Format: `## Step N: [Action Name]`

2. **Your Task**
   - Clear statement: "**Your task:** [What they need to accomplish]"

3. **Key Considerations / Questions to Think About**
   - Bulleted list of important points
   - Data format considerations
   - Design decisions needed
   - Common pitfalls to avoid

4. **Why This Matters**
   - Context: Why this step is important
   - How it relates to previous steps
   - How it enables next steps

5. **Mathematical Foundation** (when applicable)
   - Relevant formulas from ARCHITECTURES.md
   - Explanation of what the math means
   - Connection to PyTorch operations
   - Examples: `y = Wx + b`, `L = -[y·log(ŷ) + ...]`, etc.

6. **Hints / Implementation Hints**
   - Libraries/functions to consider
   - Approaches to try
   - PyTorch module names (without full code)
   - Examples: "Look for something with 'BCE' in the name"

7. **Best Practices / Important Considerations**
   - Common mistakes to avoid
   - PyTorch-specific tips (e.g., `zero_grad()`, `train()`/`eval()`)
   - Data leakage warnings
   - Memory considerations

8. **Monitoring / What to Look For**
   - Expected outputs
   - Debugging tips
   - Success indicators

**Example Markdown Cell:**
```markdown
## Step 5: Design Your MLP Architecture

Now for the core part - designing your neural network!

**Mathematical foundation:** Recall from the building blocks:
- **Linear Layer**: `y = Wx + b` where `W` is weight matrix, `b` is bias
- **Activation Function**: Introduces non-linearity (ReLU, Sigmoid)
- **Forward Pass**: Data flows through layers sequentially

**Your task:** Design an MLP using `nn.Module` with:
1. **Input layer**: How many input features? (Same as your feature vector size!)
2. **Hidden layer(s)**: Start with 1-2 hidden layers
   - Common sizes: 64, 128, or 256 neurons
   - What activation function? (ReLU is standard for hidden layers)
3. **Output layer**: 
   - How many outputs for binary classification? (1 neuron)
   - What activation function? (Sigmoid for binary classification - outputs probability 0-1)

**Architecture questions to think about:**
- How many hidden layers? (Start simple: 1-2 layers)
- How many neurons per hidden layer? (Too few = can't learn, too many = overfitting)
- Which activation functions where? (ReLU for hidden, Sigmoid for output in binary classification)

**PyTorch hint:** Use `nn.Sequential` or build custom `nn.Module` class with `__init__` and `forward` methods.
```

#### Code Cell Structure:

**Required:**
- Comment indicating which step it's for
- Empty (student adds code)

**Format:**
```python
# Add your code here for Step N: [Step Name]
```

---

### 4. Common Step Types (Adapt to Your Project)

**Important:** Not all projects will have the same steps or same number of steps. Use this as a reference guide for common step types you might include. Adapt based on your project's needs.

#### Import Libraries and Setup
- **When to include:** Always (typically first step)
- **What to cover:**
  - Required libraries: `torch`, `torch.nn`, `pandas`, `numpy`, `sklearn`, `matplotlib`
  - Purpose of each library
  - Optional vs required libraries
  - Architecture-specific libraries (e.g., `torchvision` for CNNs)

#### Load and Explore the Dataset
- **When to include:** Always (unless using synthetic data)
- **What to cover:**
  - Dataset location and format
  - Class distribution analysis (for classification tasks)
  - Data quality checks (missing values, outliers, format)
  - Statistical summaries
  - Pattern identification
  - Task-specific analysis (e.g., sequence lengths for RNNs, image sizes for CNNs)

#### Data Preprocessing / Feature Engineering
- **When to include:** Always (content varies by task)
- **What to cover:**
  - Converting input data to model-compatible format
  - Feature extraction (for tabular/text data)
  - Image preprocessing (for vision tasks)
  - Sequence preprocessing (for time series/NLP)
  - Tokenization, padding, etc. (for NLP)
  - Connection to model input requirements

#### Prepare Data for Training
- **When to include:** Always
- **What to cover:**
  - Label encoding (for classification)
  - Feature normalization/scaling (WHY it matters)
  - Train/validation/test split
  - Data leakage prevention
  - PyTorch tensor conversion
  - Dataset and DataLoader setup
  - Batch size considerations
  - Task-specific preparation (e.g., sequence bucketing for RNNs)

#### Design Model Architecture
- **When to include:** Always (core step)
- **What to cover:**
  - Architecture building blocks (from ARCHITECTURES.md)
  - Layer choices and sizes
  - Activation function selection
  - Mathematical foundations
  - PyTorch module structure (`nn.Module` vs `nn.Sequential`)
  - Design trade-offs (capacity vs overfitting)
  - Architecture-specific components (e.g., attention blocks, residual connections)

#### Define Loss Function and Optimizer
- **When to include:** Always (before training)
- **What to cover:**
  - Loss function selection based on task type
  - Mathematical formula for loss function
  - Why that loss is appropriate
  - Optimizer choice (Adam vs SGD)
  - Learning rate selection
  - Hyperparameter initialization
  - Task-specific considerations (e.g., weighted loss for imbalanced data)

#### Implement Training Loop
- **When to include:** Always (core step)
- **What to cover:**
  - Training cycle: Forward → Loss → Backward → Update
  - Epoch and batch iteration
  - Model mode management (`train()`/`eval()`)
  - Gradient management (`zero_grad()`, `no_grad()`)
  - Loss tracking
  - Validation during training
  - Early stopping considerations
  - Architecture-specific training (e.g., alternating GAN training, VAE KL annealing)

#### Evaluation and Metrics
- **When to include:** Always (after training or during validation)
- **What to cover:**
  - Task-appropriate metrics (accuracy, precision, recall, F1, IoU, BLEU, etc.)
  - Why multiple metrics matter
  - Confusion matrix interpretation
  - Threshold selection (for classification)
  - Test set evaluation
  - Baseline comparisons
  - Task-specific metrics (e.g., BLEU for translation, IoU for segmentation)

#### Visualize Training Progress
- **When to include:** Recommended for all training projects
- **What to cover:**
  - Training/validation loss curves
  - Accuracy/performance curves over epochs
  - Overfitting detection
  - Convergence identification
  - Visualization best practices
  - Task-specific visualizations (e.g., attention maps, generated samples)

#### Experimentation and Reflection
- **When to include:** Recommended for learning-focused projects
- **What to cover:**
  - Architecture variations to try
  - Hyperparameter tuning ideas
  - Regularization techniques (dropout, L2, etc.)
  - Feature engineering improvements
  - Reflection questions
  - Next steps for deeper learning

#### Additional Architecture-Specific Steps:

**For GANs:**
- Separate generator and discriminator architecture steps
- Adversarial training dynamics explanation
- Mode collapse discussion

**For VAEs:**
- Probabilistic encoder/decoder design
- KL divergence weight tuning
- Latent space exploration

**For Transformers:**
- Attention mechanism implementation
- Positional encoding setup
- Masking logic

**For U-Net:**
- Encoder-decoder structure
- Skip connection design
- Upsampling strategy

**For Multi-Model Systems:**
- Individual model designs
- Integration/ensemble approach

---

### 5. Key Concepts Review Cell (Markdown)

**Purpose:** Summarize what was learned

**Must Include:**
- Checklist of building blocks implemented
- Mathematical operations for each building block
- Brief explanation of each concept
- Connection to broader deep learning

**Format:**
```markdown
## Key Concepts Review

### Building Blocks You've Implemented:

✅ **Building Block Name** (`PyTorch module`)
- Mathematical operation: `formula`
- Brief explanation

✅ **Next Building Block**...
...
```

---

## Essential Elements to Include in ALL Templates

### 1. Mathematical Foundations
- **Always include** mathematical formulas for:
  - Linear transformations: `y = Wx + b`
  - Activation functions: `σ(x) = 1/(1+e^(-x))`, `f(x) = max(0, x)`
  - Loss functions: `L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]`
  - Optimizers: Gradient descent formula
  - Any architecture-specific math (convolutions, attention, etc.)

- **Format:** Use LaTeX-style notation that renders in markdown
- **Context:** Explain what the formula means, not just present it
- **Connection:** Link formulas to PyTorch operations

### 2. PyTorch Hints
- **Include:** Module names without full code
  - Example: "Look for `nn.Linear`", "Use `nn.BCELoss()`"
- **Avoid:** Complete code implementations
- **Guide:** Point to documentation, suggest patterns

### 3. Best Practices
- **Always mention:**
  - `optimizer.zero_grad()` before backward pass
  - `model.train()` / `model.eval()` mode switching
  - `torch.no_grad()` for validation
  - Data leakage prevention
  - Normalization on training set only
  - Early stopping considerations

### 4. Debugging Tips
- **Include guidance on:**
  - What to check if training doesn't work
  - Expected outputs at each step
  - Common error patterns
  - How to interpret metrics
  - Overfitting detection

### 5. Learning Questions
- **Add reflection prompts:**
  - "Why does this matter?"
  - "What would happen if...?"
  - "How does this relate to...?"
  - "What challenges did you face?"

### 6. Building Block Connections
- **Reference ARCHITECTURES.md:**
  - Link concepts to building blocks being learned
  - Show how concepts connect across architectures
  - Emphasize foundational vs advanced concepts

---

## Template Customization by Architecture

### For MLP Projects:
- Feature engineering emphasis (tabular/text features)
- Simple architecture choices
- Binary/multi-class classification focus
- Basic normalization needs

### For CNN Projects:
- Image preprocessing steps
- Convolution operation explanation
- Pooling layer concepts
- Spatial dimension tracking
- Feature map visualization

### For RNN/LSTM Projects:
- Sequence preprocessing
- Padding and masking
- Hidden state concepts
- Sequence-to-sequence patterns
- Bidirectional considerations

### For Transformer Projects:
- Attention mechanism deep dive
- Positional encoding details
- Multi-head attention explanation
- Masking for autoregressive models
- Encoder-decoder structure

### For GAN Projects:
- Adversarial training dynamics
- Generator vs Discriminator design
- Minimax game concept
- Training stability techniques
- Mode collapse discussion

### For VAE Projects:
- Probabilistic encoder/decoder
- KL divergence explanation
- Reparameterization trick
- Latent space concepts
- ELBO objective

---

## Code Cell Placement Rules

### Critical Rule:
**Every markdown guidance cell MUST be immediately followed by a code cell.**

This allows students to:
1. Read guidance
2. Immediately implement without scrolling
3. Work sequentially through steps
4. Keep context fresh

### Code Cell Format:
```python
# Add your code here for Step N: [Step Name]
```

Keep it simple - just a comment placeholder.

---

## Writing Style Guidelines

### DO:
✅ Use "Your task:" to clearly state objectives  
✅ Use "Why this matters:" to provide context  
✅ Use "Hint:" or "PyTorch hint:" for gentle guidance  
✅ Use mathematical notation for formulas  
✅ Use bullet points for lists  
✅ Use bold for emphasis on key terms  
✅ Ask questions to prompt thinking  
✅ Reference building blocks from ARCHITECTURES.md  
✅ Explain connections to previous steps  
✅ Provide debugging guidance  

### DON'T:
❌ Write complete code implementations  
❌ Give away solutions directly  
❌ Skip mathematical foundations  
❌ Assume prior knowledge without explanation  
❌ Use overly technical jargon without definition  
❌ Skip the "why" - always explain reasoning  
❌ Forget to connect concepts to building blocks  

---

## Template Creation Checklist

When creating a new template notebook:

**Structure:**
- [ ] Introduction cell with learning objectives
- [ ] Prerequisites & Reading cell (markdown only) - REQUIRED
- [ ] Step numbering starts from 1 and increments sequentially
- [ ] Each step has: Markdown guidance cell → Code cell
- [ ] Key concepts review cell at the end (markdown only)

**Step Planning:**
- [ ] Identify which common step types apply to your project
- [ ] Order steps logically (data → model → training → evaluation)
- [ ] Add architecture-specific steps as needed
- [ ] Ensure steps flow naturally from one to the next

**For each step (markdown cell), verify:**
- [ ] Step title with number: `## Step N: [Action Name]`
- [ ] "Your task:" clearly stated
- [ ] "Why this matters:" context provided
- [ ] Mathematical foundations included (when applicable)
- [ ] PyTorch hints provided (without full code)
- [ ] Best practices mentioned
- [ ] Debugging tips included
- [ ] Questions to prompt reflection
- [ ] Building block connections made (reference ARCHITECTURES.md)
- [ ] Code cell immediately follows markdown cell

**Example Step Planning for Different Projects:**

**MLP Project (SMS Spam):**
1. Import libraries
2. Load dataset
3. Feature engineering
4. Prepare data
5. Design MLP
6. Loss & optimizer
7. Training loop
8. Evaluation
9. Visualization
10. Experimentation

**CNN Project (Image Classification):**
1. Import libraries
2. Load dataset
3. Image preprocessing
4. Prepare data (augmentation)
5. Design CNN
6. Loss & optimizer
7. Training loop
8. Evaluation
9. Visualization
10. Experimentation

**GAN Project:**
1. Import libraries
2. Load dataset
3. Data preprocessing
4. Prepare data
5. Design generator
6. Design discriminator
7. Loss & optimizers (separate for G and D)
8. Training loop (alternating)
9. Evaluation (sample generation)
10. Visualization
11. Experimentation

---

## Example: Complete Step Template

Here's a complete example of how one step should look:

```markdown
## Step 6: Define Loss Function and Optimizer

**Loss Function - Binary Cross-Entropy:**

**Mathematical foundation:** 
- Formula: `L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]`
- Where `y ∈ {0,1}` is true label, `ŷ ∈ [0,1]` is predicted probability
- This measures how far your predicted probability is from the true label

**Why this loss?**
- Designed for binary classification
- Penalizes confident wrong predictions heavily
- Maximizes log-likelihood of correct predictions

**Your task:** Choose the appropriate PyTorch loss function. Hint: Look for something with "BCE" in the name.

---

**Optimizer - Adam:**

**Mathematical foundation:**
- Adam adapts learning rates per parameter
- Combines momentum and RMSprop benefits
- Formula involves moment estimates: `m_t`, `v_t`

**Your task:** 
- Initialize an optimizer (Adam is recommended)
- What parameters does it need? (model parameters, learning rate)
- Typical learning rate: Start with 0.001, can adjust

**Why Adam?** More robust than SGD, works well out of the box. For this project, Adam will likely converge faster.
```

```python
# Add your code here for Step 6: Define loss function and optimizer
```

---

## Quick Reference: Common Mathematical Formulas

Include these when relevant in templates:

**Linear Layer:** `y = Wx + b`  
**ReLU:** `f(x) = max(0, x)`  
**Sigmoid:** `σ(x) = 1/(1 + e^(-x))`  
**Tanh:** `tanh(x) = (e^x - e^(-x))/(e^x + e^(-x))`  
**Softmax:** `softmax(x_i) = e^(x_i) / Σ_j e^(x_j)`  
**MSE Loss:** `L = (1/n)Σ_i (y_i - ŷ_i)²`  
**BCE Loss:** `L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]`  
**Cross-Entropy:** `L = -Σ_i y_i log(ŷ_i)`  
**Gradient Descent:** `θ_(t+1) = θ_t - α·∇_θ L(θ_t)`  

---

## Notes

- **Number of steps varies:** Different projects require different steps. A simple MLP might have 8-10 steps, while a complex GAN might have 12-15 steps
- **Order matters:** Follow logical flow: Setup → Data → Model → Training → Evaluation → Analysis
- **Combine when appropriate:** Some steps can be combined (e.g., "Data Loading and Exploration") or split (e.g., "Generator Architecture" and "Discriminator Architecture" for GANs)
- **Adapt for architecture:** Architecture-specific needs may require additional steps or different step organization
- **Include dataset-specific guidance:** Format, location, preprocessing needs vary by dataset
- **Reference GOALS_EXECUTION.md:** Use it for architecture-to-problem mappings when planning steps
- **Keep steps focused:** One major concept per step makes learning easier
- **Maintain consistent structure:** While step count varies, the structure (markdown → code) should remain consistent across templates

---

## Final Reminder

The goal is **learning through implementation**, not copying solutions. Every element should guide understanding, not provide answers. Balance is key: enough guidance to succeed, not so much that learning is bypassed.


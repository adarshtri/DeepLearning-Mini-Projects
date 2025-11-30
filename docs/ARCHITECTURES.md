# Deep Learning Architectures: Building Blocks Mapping

This document maps each foundational architecture to the key building block concepts you'll master by implementing it.

---

## 1. MLP (Multi-Layer Perceptron)

**Complexity**: ⭐ Beginner  
**Prerequisites**: Basic Python, understanding of linear algebra

**Description**: The fundamental building block of deep learning - fully connected feedforward neural networks.

### Building Blocks You'll Learn:
- ✅ **Linear/Dense Layers** - Fully connected transformations (Wx + b)
- ✅ **Activation Functions** - ReLU, Sigmoid, Tanh, Softmax
- ✅ **Forward Pass** - How data flows through layers
- ✅ **Backpropagation** - Gradient computation and chain rule
- ✅ **Loss Functions** - Cross-entropy (classification), MSE (regression)
- ✅ **Optimization** - SGD, Adam optimizer basics
- ✅ **Basic Training Loop** - Forward pass, loss calculation, backprop, weight updates

#### Mathematical Foundations:

**Linear/Dense Layers**:
- Formula: `y = Wx + b`
  - `y ∈ ℝ^m` (output), `x ∈ ℝ^n` (input), `W ∈ ℝ^(m×n)` (weight matrix), `b ∈ ℝ^m` (bias)
- Matrix multiplication: Each output `y_i = Σ_j W_ij * x_j + b_i`
- PyTorch: `nn.Linear(in_features=n, out_features=m)` implements this
- Forward: `output = W @ input + b` (where `@` is matrix multiplication)
- Backward: Gradients flow via `∂L/∂W = ∂L/∂y @ x^T`, `∂L/∂b = Σ(∂L/∂y)`, `∂L/∂x = W^T @ ∂L/∂y`

**Activation Functions**:
- **ReLU**: `f(x) = max(0, x)`
  - Derivative: `f'(x) = 1 if x > 0, else 0`
  - PyTorch: `nn.ReLU()` or `F.relu()`
- **Sigmoid**: `σ(x) = 1/(1 + e^(-x))`
  - Derivative: `σ'(x) = σ(x)(1 - σ(x))`
  - PyTorch: `nn.Sigmoid()` or `torch.sigmoid()`
- **Tanh**: `tanh(x) = (e^x - e^(-x))/(e^x + e^(-x))`
  - Derivative: `tanh'(x) = 1 - tanh²(x)`
  - PyTorch: `nn.Tanh()` or `torch.tanh()`
- **Softmax**: `softmax(x_i) = e^(x_i) / Σ_j e^(x_j)`
  - Converts logits to probability distribution: `Σ_i softmax(x_i) = 1`
  - PyTorch: `nn.Softmax(dim=1)` or `F.softmax(x, dim=1)`

**Forward Pass**:
- For MLP with `L` layers: `h_0 = x`, `h_l = σ_l(W_l h_(l-1) + b_l)` for `l = 1...L`
- Final output: `ŷ = h_L`
- Composition: `ŷ = f_L ∘ f_(L-1) ∘ ... ∘ f_1(x)` where each `f_l` is `σ_l(W_l · + b_l)`

**Backpropagation (Chain Rule)**:
- Loss gradient w.r.t. layer `l`: `∂L/∂W_l = ∂L/∂h_l · ∂h_l/∂W_l`
- Chain rule: `∂L/∂h_(l-1) = ∂L/∂h_l · ∂h_l/∂h_(l-1)`
- Gradient flow: Start from `∂L/∂ŷ`, propagate backwards through layers
- PyTorch: Automatic via `loss.backward()`, uses autograd

**Loss Functions**:
- **Mean Squared Error (MSE)**: `L = (1/n)Σ_i (y_i - ŷ_i)²`
  - For regression tasks
  - PyTorch: `nn.MSELoss()` or `F.mse_loss(pred, target)`
- **Binary Cross-Entropy**: `L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]`
  - For binary classification (`y ∈ {0,1}`)
  - PyTorch: `nn.BCELoss()` or `F.binary_cross_entropy()`
- **Cross-Entropy (Multi-class)**: `L = -Σ_i y_i log(ŷ_i)`
  - For multi-class classification (one-hot `y`, probability `ŷ`)
  - PyTorch: `nn.CrossEntropyLoss()` (combines LogSoftmax + NLLLoss)

**Optimization**:
- **Gradient Descent**: `θ_(t+1) = θ_t - α·∇_θ L(θ_t)`
  - `α`: learning rate, `∇_θ L`: gradient of loss w.r.t. parameters
- **SGD (Stochastic)**: Same but uses batch gradient `∇_θ L_batch`
- **Adam**: Adaptive learning rates using moment estimates:
  - `m_t = β₁·m_(t-1) + (1-β₁)·g_t` (momentum)
  - `v_t = β₂·v_(t-1) + (1-β₂)·g_t²` (squared gradients)
  - `θ_(t+1) = θ_t - α·(m̂_t)/(√(v̂_t) + ε)`
  - PyTorch: `torch.optim.Adam(model.parameters(), lr=0.001)`

### Suggested Dataset Types:
- Tabular data (classification/regression)
- Simple image classification (flattened images)
- Function approximation

### Key Concepts Depth:
- Understanding weight matrices and biases
- Non-linearity through activations
- Gradient descent intuition
- Overfitting basics

---

## 2. CNN (Convolutional Neural Network)

**Complexity**: ⭐⭐ Intermediate  
**Prerequisites**: MLP, understanding of convolutions

**Description**: Specialized for spatial data processing, revolutionizing computer vision.

### Building Blocks You'll Learn:
- ✅ **Convolution Operations** - Conv2D, filters, kernels, stride, padding
- ✅ **Pooling Layers** - Max pooling, average pooling (spatial downsampling)
- ✅ **Feature Maps** - How CNNs learn hierarchical features
- ✅ **Flattening** - Transition from conv layers to dense layers
- ✅ **Spatial Invariance** - Translation invariance through convolutions
- ✅ **Channel Dimension** - Multiple filters per layer
- ✅ **Receptive Field** - Understanding what each neuron "sees"

#### Mathematical Foundations:

**Convolution Operations (2D)**:
- Discrete convolution: `(I * K)[i,j] = Σ_m Σ_n I[i-m, j-n] · K[m,n]`
  - `I`: input image/feature map, `K`: kernel/filter, `*`: convolution operator
- Cross-correlation (what PyTorch uses): `(I ⋆ K)[i,j] = Σ_m Σ_n I[i+m, j+n] · K[m,n]`
  - Same as convolution but without flipping the kernel
- With stride `s`: Output size `⌊(W - K + 2P)/s⌋ + 1` where `W`=input width, `K`=kernel size, `P`=padding
- PyTorch: `nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)`
- With bias: `output[i,j] = (I ⋆ K)[i,j] + b` per channel

**Pooling Layers**:
- **Max Pooling**: `output[i,j] = max{I[m,n] : (m,n) ∈ pool_window(i,j)}`
  - Selects maximum value in window (typically 2×2)
  - PyTorch: `nn.MaxPool2d(kernel_size, stride)`
- **Average Pooling**: `output[i,j] = (1/|W|) Σ_{(m,n)∈W} I[m,n]`
  - `W`: pooling window, `|W|`: window size
  - PyTorch: `nn.AvgPool2d(kernel_size, stride)`
- Both reduce spatial dimensions while preserving channels

### Additional Concepts:
- Data augmentation (rotation, flip, crop)
- Image preprocessing and normalization
- Batch processing of images

### Suggested Dataset Types:
- Image classification (CIFAR-10, MNIST, Fashion-MNIST)
- Image recognition tasks

### Key Concepts Depth:
- Local connectivity vs full connectivity
- Parameter sharing in convolutions
- Hierarchical feature learning (edges → textures → objects)

---

## 3. RNN (Recurrent Neural Network)

**Complexity**: ⭐⭐ Intermediate  
**Prerequisites**: MLP, understanding of sequences

**Description**: Networks that process sequential data by maintaining hidden states.

### Building Blocks You'll Learn:
- ✅ **Recurrent Layers** - Processing sequences step by step
- ✅ **Hidden States** - Maintaining memory across time steps
- ✅ **Sequential Processing** - Unfolding through time
- ✅ **Variable Length Sequences** - Handling different sequence lengths
- ✅ **Gradient Flow in Sequences** - Vanishing/exploding gradients
- ✅ **Bidirectional RNNs** - Processing sequences forward and backward
- ✅ **Sequence-to-Sequence** - Encoder-decoder basics

#### Mathematical Foundations:

**Recurrent Layer (Vanilla RNN)**:
- Hidden state update: `h_t = tanh(W_hh · h_(t-1) + W_xh · x_t + b_h)`
  - `h_t ∈ ℝ^d`: hidden state at time `t`, `x_t ∈ ℝ^n`: input at time `t`
  - `W_hh`: hidden-to-hidden weights, `W_xh`: input-to-hidden weights
- Output (if needed): `y_t = W_hy · h_t + b_y`
- Unfolding: RNN can be "unfolded" into feedforward network sharing weights across time
- PyTorch: `nn.RNN(input_size, hidden_size, num_layers)`

**Backpropagation Through Time (BPTT)**:
- Gradient flows backward: `∂L/∂h_t = ∂L/∂y_t · W_hy + ∂L/∂h_(t+1) · W_hh`
- Problem: Gradients multiply `W_hh` repeatedly → vanishing if `|W_hh| < 1`, exploding if `|W_hh| > 1`
- Truncated BPTT: Limit backprop to fixed number of steps

**Bidirectional RNN**:
- Forward: `h_t^→ = tanh(W_hh^→ · h_(t-1)^→ + W_xh^→ · x_t)`
- Backward: `h_t^← = tanh(W_hh^← · h_(t+1)^← + W_xh^← · x_t)`
- Combined: `h_t = [h_t^→; h_t^←]` (concatenation)
- PyTorch: `nn.RNN(..., bidirectional=True)` gives output size `hidden_size × 2`

### Additional Concepts:
- Padding and masking for variable-length sequences
- Teacher forcing in training
- Time-distributed layers

### Suggested Dataset Types:
- Time series prediction
- Text classification (simple)
- Sequential pattern recognition

### Key Concepts Depth:
- Why RNNs need shared weights across time
- Sequential dependencies and context
- Challenges with long sequences

---

## 4. LSTM/GRU (Long Short-Term Memory / Gated Recurrent Unit)

**Complexity**: ⭐⭐⭐ Advanced  
**Prerequisites**: RNN, understanding of gradient problems

**Description**: Advanced RNN variants that solve vanishing gradient problems through gating mechanisms.

### Building Blocks You'll Learn:
- ✅ **Gating Mechanisms** - Forget, input, output gates (LSTM)
- ✅ **Cell State** - Long-term memory storage
- ✅ **Hidden State** - Short-term memory
- ✅ **Gradient Flow** - How gates preserve gradients
- ✅ **Bidirectional LSTM** - Context from both directions
- ✅ **LSTM vs GRU** - Trade-offs between complexity and performance

#### Mathematical Foundations:

**LSTM (Long Short-Term Memory)**:
- **Forget Gate**: `f_t = σ(W_f · [h_(t-1), x_t] + b_f)`
- **Input Gate**: `i_t = σ(W_i · [h_(t-1), x_t] + b_i)`
- **Candidate Values**: `C̃_t = tanh(W_C · [h_(t-1), x_t] + b_C)`
- **Cell State Update**: `C_t = f_t ⊙ C_(t-1) + i_t ⊙ C̃_t`
  - `⊙`: element-wise multiplication, `C_t`: long-term memory
- **Output Gate**: `o_t = σ(W_o · [h_(t-1), x_t] + b_o)`
- **Hidden State**: `h_t = o_t ⊙ tanh(C_t)`
- PyTorch: `nn.LSTM(input_size, hidden_size, num_layers)`

**Key Insight**: Cell state `C_t` has additive update `C_t = f_t ⊙ C_(t-1) + ...`, allowing gradients to flow through addition (no vanishing gradient problem)

**GRU (Gated Recurrent Unit)** - Simplified LSTM:
- **Reset Gate**: `r_t = σ(W_r · [h_(t-1), x_t])`
- **Update Gate**: `z_t = σ(W_z · [h_(t-1), x_t])`
- **Candidate**: `h̃_t = tanh(W · [r_t ⊙ h_(t-1), x_t])`
- **Hidden**: `h_t = (1 - z_t) ⊙ h_(t-1) + z_t ⊙ h̃_t`
- Fewer parameters than LSTM, similar performance
- PyTorch: `nn.GRU(input_size, hidden_size, num_layers)`

### Additional Concepts:
- Sequence-to-sequence with attention
- Stacked LSTMs
- Dropout in recurrent layers

### Suggested Dataset Types:
- Language modeling
- Machine translation (basic)
- Sentiment analysis
- Speech recognition

### Key Concepts Depth:
- Why simple RNNs fail on long sequences
- How gates control information flow
- Computational graphs with gates

---

## 5. Transformer

**Complexity**: ⭐⭐⭐⭐ Advanced  
**Prerequisites**: Understanding of attention, embeddings, sequence models

**Description**: Attention-based architecture that revolutionized NLP and beyond.

### Building Blocks You'll Learn:
- ✅ **Self-Attention Mechanism** - Query, Key, Value (QKV) attention
- ✅ **Multi-Head Attention** - Parallel attention heads
- ✅ **Positional Encoding** - Injecting sequence order information
- ✅ **Layer Normalization** - Normalization across features (vs batch)
- ✅ **Residual Connections** - Skip connections in Transformers
- ✅ **Feedforward Networks** - Position-wise MLPs
- ✅ **Encoder-Decoder Architecture** - Two-stack design
- ✅ **Masked Attention** - Causal masking for autoregressive models

#### Mathematical Foundations:

**Scaled Dot-Product Attention**:
- Query, Key, Value matrices: `Q = XW_Q`, `K = XW_K`, `V = XW_V`
- Attention scores: `Attention(Q,K,V) = softmax(QK^T / √d_k) · V`
  - `√d_k`: scaling factor (typically `√(d_model)`) prevents softmax saturation
  - Each row of `softmax(QK^T / √d_k)` is attention distribution over positions
- PyTorch: `F.scaled_dot_product_attention(Q, K, V, mask=mask)`

**Multi-Head Attention**:
- Multiple attention heads in parallel: `head_i = Attention(QW_Q_i, KW_K_i, VW_V_i)`
- Concatenate: `MultiHead(Q,K,V) = Concat(head_1, ..., head_h)W_O`
  - `h`: number of heads, `W_O`: output projection
- PyTorch: `nn.MultiheadAttention(embed_dim, num_heads)`

**Positional Encoding** (Sinusoidal):
- For position `pos` and dimension `i`:
  - `PE_(pos, 2i) = sin(pos / 10000^(2i/d_model))`
  - `PE_(pos, 2i+1) = cos(pos / 10000^(2i/d_model))`
- Added to embeddings: `X = Embedding + PE`
- PyTorch: Can use `nn.Embedding` with learned positional encodings or custom sinusoidal

**Layer Normalization**:
- Normalize across features (not batch): `LN(x) = γ ⊙ (x - μ)/σ + β`
  - `μ = mean(x)`, `σ = std(x)`, `γ, β`: learnable parameters
- Applied per sample independently
- PyTorch: `nn.LayerNorm(normalized_shape)`

**Residual Connections**:
- `output = LayerNorm(input + Sublayer(input))`
- Allows identity mapping and gradient flow
- PyTorch: `output = x + self.sublayer(x)` (then normalize)

**Masked Attention** (Causal):
- For autoregressive models: mask upper triangle of attention matrix
- `mask[i,j] = -∞ if j > i, else 0` (before softmax)
- Prevents looking at future tokens during training

### Additional Concepts:
- Scaled dot-product attention mathematics
- Transformer blocks (encoder/decoder)
- Cross-attention (in decoder)

### Suggested Dataset Types:
- Machine translation
- Text generation
- Sequence-to-sequence tasks

### Key Concepts Depth:
- Why attention outperforms recurrence
- Attention as a learnable similarity function
- Parallelization advantages

---

## 6. ResNet (Residual Network)

**Complexity**: ⭐⭐⭐ Advanced  
**Prerequisites**: CNN, understanding of deep network challenges

**Description**: Deep CNNs with skip connections that enable training very deep networks.

### Building Blocks You'll Learn:
- ✅ **Residual Blocks** - Skip connections (identity mapping)
- ✅ **Batch Normalization** - Normalizing activations per batch
- ✅ **Deep Network Training** - Solving degradation problem
- ✅ **Identity Mapping** - Shortcut connections
- ✅ **Residual Learning** - Learning residuals instead of mappings
- ✅ **Bottleneck Blocks** - 1x1 convolutions for efficiency

#### Mathematical Foundations:

**Residual Block**:
- Formula: `y = F(x, {W_i}) + x`
  - `F(x, {W_i})`: residual function (conv layers), `x`: identity/skip connection
- Learning: Instead of `H(x)`, learn `F(x) = H(x) - x`, so `H(x) = F(x) + x`
- Benefits: Easier to learn identity (`F(x) = 0`) than complex mapping
- PyTorch: `output = self.conv_layers(x) + x` (requires matching dimensions)

**Batch Normalization**:
- Normalize across batch dimension: `BN(x) = γ ⊙ (x - μ_B)/√(σ_B² + ε) + β`
  - `μ_B = (1/m)Σ_i x_i` (batch mean), `σ_B² = (1/m)Σ_i (x_i - μ_B)²` (batch variance)
  - `γ, β`: learnable scale/shift, `ε`: small constant (e.g., 1e-5)
- During training: use batch statistics; during inference: use running averages
- PyTorch: `nn.BatchNorm2d(num_features)`

**Bottleneck Block** (1×1 Convolutions):
- Reduces channels: `1×1 conv` → `3×3 conv` → `1×1 conv` (expand)
- Formula: `output = Conv1×1(Conv3×3(Conv1×1(input)))`
- Reduces computation: `O(C_in × C_out × K²)` → `O(C_in × C_reduced × K²)` when `C_reduced < C_out`

### Additional Concepts:
- Why deep networks were hard to train
- Pre-activation vs post-activation
- Projection shortcuts

### Suggested Dataset Types:
- Image classification (ImageNet-style)
- Deep CNN applications
- Transfer learning base models

### Key Concepts Depth:
- Vanishing gradients in deep CNNs
- How residuals make optimization easier
- Architecture variations (ResNet-18, 34, 50, 101, 152)

---

## 7. U-Net

**Complexity**: ⭐⭐⭐ Advanced  
**Prerequisites**: CNN, understanding of encoder-decoder patterns

**Description**: Encoder-decoder architecture with skip connections for dense prediction tasks.

### Building Blocks You'll Learn:
- ✅ **Encoder-Decoder Architecture** - Downsampling and upsampling paths
- ✅ **Skip Connections** - Concatenating encoder features to decoder
- ✅ **Upsampling** - Transposed convolutions, interpolation
- ✅ **Pixel-wise Predictions** - Dense output maps
- ✅ **Symmetric Architecture** - Expanding path mirrors contracting path
- ✅ **Multi-scale Features** - Combining features at different resolutions

#### Mathematical Foundations:

**Encoder-Decoder (U-Net)**:
- **Encoder**: `h_0 = x`, `h_l = Downsample(Conv(h_(l-1)))` for `l = 1...L`
  - Progressively downsamples: `H×W → H/2×W/2 → ... → H/(2^L)×W/(2^L)`
- **Decoder**: `d_L = h_L`, `d_l = Upsample(Concat(Conv(d_(l+1)), h_l))`
  - Upsamples back to original resolution with skip connections
- **Skip Connections**: Feature concatenation: `[encoder_features; decoder_features]`
  - Preserves spatial detail lost during downsampling
- PyTorch: `torch.cat([decoder_feat, encoder_feat], dim=1)` then conv

**Transposed Convolution (Deconvolution)**:
- Inverse operation of convolution: `(I * K^T)[i,j]`
  - Increases spatial dimensions
- Output size: `W_out = (W_in - 1) × stride - 2×padding + kernel_size`
- PyTorch: `nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding)`

**Upsampling Alternatives**:
- **Bilinear Interpolation**: Weighted average of 4 nearest neighbors
  - `f(x,y) = Σ_i Σ_j f(i,j) · w_i(x) · w_j(y)` where `w` are linear weights
- PyTorch: `F.interpolate(x, scale_factor=2, mode='bilinear')`

**Pixel-wise Loss (Segmentation)**:
- **Dice Loss**: `L_Dice = 1 - (2|pred ∩ gt|)/(|pred| + |gt|)`
- **IoU (Intersection over Union)**: `IoU = |pred ∩ gt| / |pred ∪ gt|`
- For binary segmentation: apply per pixel, then average

### Additional Concepts:
- Transposed convolution (deconvolution)
- Bilinear interpolation upsampling
- Dice loss, IoU metrics for segmentation

### Suggested Dataset Types:
- Image segmentation (medical, satellite)
- Object detection (mask-based)
- Image-to-image translation

### Key Concepts Depth:
- Why skip connections preserve spatial detail
- Dense prediction vs classification
- Combining low-level and high-level features

---

## 8. GAN (Generative Adversarial Network)

**Complexity**: ⭐⭐⭐⭐ Advanced  
**Prerequisites**: CNN, understanding of adversarial training

**Description**: Two networks (generator and discriminator) competing in a minimax game.

### Building Blocks You'll Learn:
- ✅ **Adversarial Training** - Two-network game dynamics
- ✅ **Generator Network** - Creating fake data from noise
- ✅ **Discriminator Network** - Distinguishing real from fake
- ✅ **Adversarial Loss** - Binary cross-entropy for discrimination
- ✅ **Minimax Game** - Optimizing competing objectives
- ✅ **Latent Space** - Random noise as input to generator

#### Mathematical Foundations:

**Minimax Game**:
- Objective: `min_G max_D V(D,G) = E[log D(x)] + E[log(1 - D(G(z)))]`
  - `D`: discriminator, `G`: generator, `x`: real data, `z`: random noise
- **Discriminator** maximizes: `L_D = -[log D(x) + log(1 - D(G(z)))]`
  - Tries to: `D(x) → 1` (real), `D(G(z)) → 0` (fake)
- **Generator** minimizes: `L_G = -log D(G(z))` (or `log(1 - D(G(z)))`)
  - Tries to make `D(G(z)) → 1` (fool discriminator)
- Nash equilibrium: Optimal when `D` can't distinguish real from fake

**Generator Network**:
- Maps noise to data: `G: z → x̃` where `z ~ N(0,I)` or `z ~ Uniform(-1,1)`
- Typically uses transposed convolutions: `z → Linear → ConvTranspose → ... → image`
- PyTorch: Build decoder-like network with `nn.ConvTranspose2d`

**Discriminator Network**:
- Binary classifier: `D: x → [0,1]` (probability of being real)
- Uses standard CNN: `image → Conv → ... → Linear → sigmoid`
- PyTorch: Standard CNN classifier ending with `nn.Sigmoid()`

**Adversarial Loss** (Vanilla GAN):
- Discriminator loss: `L_D = -[y·log D(x) + (1-y)·log(1-D(x))]` where `y=1` for real, `y=0` for fake
- Generator loss: `L_G = -log D(G(z))` (non-saturating version)
- Alternative: `L_G = log(1 - D(G(z)))` (original, saturates early)

**Latent Space**:
- `z ∈ ℝ^d` where `d` is latent dimension (e.g., 100)
- Typically: `z ~ N(0,I)` (Gaussian) or `z ~ Uniform(-1,1)`
- Represents compressed representation that generator decodes

### Additional Concepts:
- Mode collapse problem
- Training stability techniques
- Wasserstein GAN improvements
- Conditional GANs

### Suggested Dataset Types:
- Image generation
- Data augmentation
- Creative applications (art, faces)

### Key Concepts Depth:
- Why adversarial training works
- Nash equilibrium in training
- Balance between generator and discriminator

---

## 9. Autoencoder / VAE (Variational Autoencoder)

**Complexity**: ⭐⭐⭐ Advanced  
**Prerequisites**: MLP/CNN, understanding of latent representations

**Description**: Unsupervised learning through compression and reconstruction with learned latent spaces.

### Building Blocks You'll Learn:
- ✅ **Encoder Network** - Compressing input to latent representation
- ✅ **Decoder Network** - Reconstructing from latent space
- ✅ **Reconstruction Loss** - MSE or BCE for reconstruction quality
- ✅ **Latent Space** - Learned compressed representation
- ✅ **Variational Inference** (VAE) - Probabilistic latent space
- ✅ **Reparameterization Trick** (VAE) - Differentiable sampling
- ✅ **KL Divergence** (VAE) - Regularization for latent distribution

#### Mathematical Foundations:

**Autoencoder**:
- **Encoder**: `z = Encoder(x)`, maps `x ∈ ℝ^n → z ∈ ℝ^m` where `m < n` (compression)
- **Decoder**: `x̃ = Decoder(z)`, maps `z → x̃ ∈ ℝ^n` (reconstruction)
- **Loss**: `L = ||x - x̃||²` (MSE) or `L = -Σ_i [x_i log x̃_i + (1-x_i) log(1-x̃_i)]` (BCE)
- PyTorch: Two networks (encoder + decoder) trained end-to-end

**Variational Autoencoder (VAE)**:
- Probabilistic encoder: `q_φ(z|x) = N(μ_φ(x), σ_φ(x)² I)`
  - Encoder outputs `μ, log σ²` (parameters of Gaussian distribution)
- Probabilistic decoder: `p_θ(x|z) = N(μ_θ(z), σ_θ(z)² I)` or Bernoulli
- **ELBO (Evidence Lower Bound)**: 
  - `log p(x) ≥ E_q[log p_θ(x|z)] - KL(q_φ(z|x) || p(z))`
  - `= Reconstruction - KL_regularization`

**Reconstruction Loss**:
- For real-valued data: `L_recon = -E_q[log p_θ(x|z)] ≈ ||x - μ_θ(z)||²`
- For binary data: `L_recon = -E_q[Σ_i x_i log μ_θ(z)_i + (1-x_i) log(1-μ_θ(z)_i)]`

**KL Divergence** (VAE Regularization):
- `KL(N(μ, σ²) || N(0,1)) = -½Σ_i [1 + log σ_i² - μ_i² - σ_i²]`
  - Encourages latent distribution to match prior `p(z) = N(0,I)`
  - Closed-form when both are Gaussians

**Reparameterization Trick**:
- Sample `z` from `N(μ, σ²)`: `z = μ + σ ⊙ ε` where `ε ~ N(0,I)`
  - Makes sampling differentiable (gradient flows through `μ, σ`)
- PyTorch: `z = mu + std * torch.randn_like(mu)`

**Total VAE Loss**:
- `L_VAE = L_recon + β·L_KL`
  - `β`: KL weight (β-VAE), typically `β=1` initially
- PyTorch: `loss = reconstruction_loss + kl_weight * kl_loss`

### Additional Concepts:
- Dimensionality reduction
- Denoising autoencoders
- Sparse autoencoders
- Anomaly detection applications

### Suggested Dataset Types:
- Unsupervised feature learning
- Image denoising
- Anomaly detection
- Data compression

### Key Concepts Depth:
- Learning meaningful representations
- VAE: Why use probabilistic latent space
- Interpolation in latent space

---

## 10. Vision Transformer (ViT)

**Complexity**: ⭐⭐⭐⭐ Advanced  
**Prerequisites**: Transformer, CNN basics, understanding of patch embeddings

**Description**: Applying Transformer architecture to vision tasks by treating image patches as sequences.

### Building Blocks You'll Learn:
- ✅ **Patch Embeddings** - Converting image patches to tokens
- ✅ **Position Embeddings for Images** - 2D positional encoding
- ✅ **Class Token** - Learnable classification token
- ✅ **Multi-head Self-Attention on Patches** - Spatial attention
- ✅ **Hybrid Architectures** - CNN + Transformer combinations
- ✅ **Transfer Learning** - Pre-training on large datasets

#### Mathematical Foundations:

**Patch Embeddings**:
- Split image `I ∈ ℝ^(H×W×C)` into `N` patches of size `P×P`: `x_p ∈ ℝ^(P²·C)`
  - `N = (H/P) × (W/P)` patches
- Linear projection: `z_p = x_p W_E + b_E` where `W_E ∈ ℝ^(P²·C×d_model)`
  - Each patch becomes token `z_p ∈ ℝ^d_model`
- PyTorch: `patches = image.unfold()` then `nn.Linear(P²·C, d_model)`

**Position Embeddings** (2D):
- Learnable: `z_p = PatchEmbed(x_p) + PositionEmbed(pos_p)`
  - `pos_p`: 2D position `(i,j)` of patch, learned embedding vector
- Sinusoidal (alternative): Extend 1D sinusoidal to 2D
  - `PE(pos, 2i) = sin(pos_x / 10000^(2i/d))` and `PE(pos, 2i+1) = cos(pos_y / 10000^(2i/d))`

**Class Token**:
- Prepend learnable token: `z_0 = [class_token; z_1; ...; z_N]`
- `z_0` aggregates information via attention: `z_0' = Attention(z_0, [z_0, z_1, ..., z_N])`
- Final classification: `y = MLP(z_0^(L))` where `L` is final layer
- PyTorch: `self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))`

**Multi-head Self-Attention on Patches**:
- Same as Transformer attention but applied to patch tokens
- `Attention(z_i, z_j)` computes similarity between patches `i` and `j`
- Captures long-range spatial dependencies (unlike CNN's local receptive field)

**Hybrid Architectures**:
- CNN backbone → feature maps → patches → Transformer
- Formula: `z = PatchEmbed(CNN(x))` then apply Transformer
- Combines CNN inductive biases (translation equivariance) with Transformer flexibility

### Additional Concepts:
- How to adapt sequence models to vision
- Patch-based processing
- Vision vs NLP differences

### Suggested Dataset Types:
- Image classification (ImageNet)
- Transfer learning applications
- Comparison with CNNs

### Key Concepts Depth:
- Why patches work for vision
- Attention visualization in images
- Comparison: ViT vs CNN inductive biases

---

## Concept Mastery Checklist

Use this to track which building blocks you've mastered:

### Core Operations
- [ ] Linear/Dense layers
- [ ] Convolutional layers (1D, 2D)
- [ ] Pooling operations
- [ ] Recurrent layers

### Normalization & Regularization
- [ ] Batch Normalization
- [ ] Layer Normalization
- [ ] Dropout
- [ ] Data Augmentation

### Advanced Mechanisms
- [ ] Skip/Residual connections
- [ ] Attention mechanisms
- [ ] Gating (LSTM/GRU)
- [ ] Positional encoding

### Training Techniques
- [ ] Loss functions (MSE, Cross-entropy, Adversarial)
- [ ] Optimizers (SGD, Adam)
- [ ] Learning rate scheduling
- [ ] Gradient clipping

### Architecture Patterns
- [ ] Encoder-decoder
- [ ] Sequence-to-sequence
- [ ] Adversarial training
- [ ] Variational inference


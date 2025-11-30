# Goals Execution Guide

This document provides quick-reference tables for architectures, fundamental topics, and mathematical concepts to guide your learning and project execution.

---

## Table 1: Architecture → Problem Spaces → Mini Project Ideas

| Architecture | Sample Problem Spaces | Sample Mini Project Ideas |
|--------------|---------------------|--------------------------|
| **MLP** | Tabular data classification/regression, Simple image classification (flattened), Function approximation | Spam email detection, House price prediction, Iris classification, Handwritten digit recognition (flattened), Wine quality prediction |
| **CNN** | Image classification, Object recognition, Computer vision tasks | CIFAR-10 image classification, Fashion-MNIST classification, Cat vs Dog classification, Traffic sign recognition, Medical image classification |
| **RNN** | Time series prediction, Simple text classification, Sequential pattern recognition | Stock price prediction, Weather forecasting, Text sentiment analysis (simple), Energy consumption prediction, Music generation (simple) |
| **LSTM/GRU** | Language modeling, Machine translation (basic), Sentiment analysis, Speech recognition | Movie review sentiment analysis, Character-level language model, Time series forecasting (long sequences), Named entity recognition, Speech emotion recognition |
| **Transformer** | Machine translation, Text generation, Sequence-to-sequence tasks | English-French translation, Text summarization, Question answering, Chatbot (basic), Code completion |
| **ResNet** | Deep image classification, Transfer learning, Feature extraction | ImageNet-style classification, Fine-tuning on custom dataset, Image similarity search, Medical diagnosis from X-rays, Plant disease detection |
| **U-Net** | Image segmentation, Medical imaging, Dense prediction, Object detection (mask-based) | Medical image segmentation (lungs, tumors), Satellite image segmentation, Road lane detection, Object instance segmentation, Artistic style transfer (semantic) |
| **GAN** | Image generation, Data augmentation, Creative applications | Generate realistic faces, Create artwork, Data augmentation for small datasets, Generate anime characters, Deepfake detection (as discriminator) |
| **Autoencoder/VAE** | Unsupervised feature learning, Image denoising, Anomaly detection, Data compression | Image denoising, Anomaly detection in credit card transactions, Dimensionality reduction visualization, Generate new faces (VAE), Remove noise from photos |
| **Vision Transformer (ViT)** | Image classification, Transfer learning, Vision tasks | ImageNet classification, Fine-tuning for custom image classification, Compare ViT vs CNN performance, Multi-label image classification, Medical image analysis |

---

## Table 2: Fundamental Deep Learning Topics → Architectures → PyTorch Implementation

| DL Fundamental Topic | Applicable Architectures | PyTorch Implementation / Code Reference |
|---------------------|-------------------------|----------------------------------------|
| **Linear/Dense Layers** | MLP, Transformer (Feedforward), ViT, Autoencoder/VAE | `nn.Linear(in_features, out_features)` |
| **Activation Functions (ReLU)** | MLP | `nn.ReLU()`, `F.relu()`, `torch.relu()` |
| **Activation Functions (Sigmoid)** | MLP, GAN (Discriminator) | `nn.Sigmoid()`, `torch.sigmoid()` |
| **Activation Functions (Tanh)** | MLP, RNN, LSTM/GRU | `nn.Tanh()`, `torch.tanh()` |
| **Activation Functions (Softmax)** | MLP, Transformer | `nn.Softmax(dim=1)`, `F.softmax(x, dim=1)` |
| **Forward Pass** | MLP, All architectures | Composition of layers: `output = layer(input)` |
| **Backpropagation** | MLP, All architectures | `loss.backward()` - automatic via autograd |
| **Loss Functions (MSE)** | MLP, Autoencoder/VAE | `nn.MSELoss()`, `F.mse_loss(pred, target)` |
| **Loss Functions (Binary Cross-Entropy)** | MLP, GAN | `nn.BCELoss()`, `F.binary_cross_entropy()` |
| **Loss Functions (Cross-Entropy)** | MLP, CNN, ResNet, ViT | `nn.CrossEntropyLoss()` (combines LogSoftmax + NLLLoss) |
| **Optimization (SGD)** | MLP, All architectures | `torch.optim.SGD(model.parameters(), lr=0.01)` |
| **Optimization (Adam)** | MLP, All architectures | `torch.optim.Adam(model.parameters(), lr=0.001)` |
| **Convolution Operations (2D)** | CNN, ResNet, U-Net, GAN | `nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)` |
| **Max Pooling** | CNN, ResNet | `nn.MaxPool2d(kernel_size, stride)` |
| **Average Pooling** | CNN, ResNet | `nn.AvgPool2d(kernel_size, stride)` |
| **Flattening** | CNN, ResNet, ViT | `x.view(batch_size, -1)` or `torch.flatten(x, start_dim=1)` |
| **Recurrent Layers** | RNN, LSTM/GRU | `nn.RNN(input_size, hidden_size, num_layers)`, `nn.LSTM(...)`, `nn.GRU(...)` |
| **Bidirectional RNN/LSTM** | RNN, LSTM/GRU | `nn.RNN(..., bidirectional=True)`, `nn.LSTM(..., bidirectional=True)` |
| **Self-Attention Mechanism** | Transformer, ViT | `F.scaled_dot_product_attention(Q, K, V, mask=mask)` |
| **Multi-Head Attention** | Transformer, ViT | `nn.MultiheadAttention(embed_dim, num_heads)` |
| **Positional Encoding** | Transformer, ViT | `nn.Embedding(max_seq_len, d_model)` (learned) or custom sinusoidal |
| **Layer Normalization** | Transformer, ViT | `nn.LayerNorm(normalized_shape)` |
| **Residual/Skip Connections** | ResNet, U-Net, Transformer | `output = x + self.sublayer(x)` or `torch.cat([x, skip_feat], dim=1)` |
| **Batch Normalization** | ResNet | `nn.BatchNorm2d(num_features)` |
| **1×1 Convolutions (Bottleneck)** | ResNet | `nn.Conv2d(..., kernel_size=1)` |
| **Encoder-Decoder Architecture** | U-Net, Autoencoder/VAE, RNN (Seq2Seq) | Two networks: encoder and decoder |
| **Transposed Convolution** | U-Net, GAN (Generator) | `nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding)` |
| **Bilinear Interpolation** | U-Net | `F.interpolate(x, scale_factor=2, mode='bilinear')` |
| **Adversarial Training** | GAN | Alternating training of generator and discriminator |
| **Generator Network** | GAN | Decoder-like network with `nn.ConvTranspose2d` |
| **Discriminator Network** | GAN | CNN classifier ending with `nn.Sigmoid()` |
| **Variational Inference** | VAE | Encoder outputs `μ` and `log σ²`, reparameterization trick |
| **Reparameterization Trick** | VAE | `z = mu + std * torch.randn_like(mu)` |
| **KL Divergence Loss** | VAE | `kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())` |
| **Patch Embeddings** | ViT | `patches = image.unfold()` then `nn.Linear(P²·C, d_model)` |
| **Class Token** | ViT | `self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))` |
| **Dropout** | MLP, CNN, Transformer | `nn.Dropout(p=0.5)` |
| **Data Augmentation** | CNN, ResNet, ViT | `transforms.RandomRotation()`, `transforms.RandomFlip()`, etc. |

---

## Table 3: Mathematical Concepts → DL Topics → Formulas → Relevance in Deep Learning

| Mathematical Concept | Related DL Fundamental Topic | Math Formula | Brief Explanation of Relevance |
|----------------------|------------------------------|--------------|-------------------------------|
| **Linear Transformation** | Linear/Dense Layers | `y = Wx + b` where `y ∈ ℝ^m`, `x ∈ ℝ^n`, `W ∈ ℝ^(m×n)` | Core operation in neural networks. Maps input to output space. Enables feature transformation and combination. |
| **Matrix Multiplication** | Linear/Dense Layers | `y_i = Σ_j W_ij * x_j + b_i` | Computes weighted combinations of inputs. Each output neuron combines all input features with learned weights. |
| **ReLU Activation** | Activation Functions | `f(x) = max(0, x)`, derivative: `f'(x) = 1 if x > 0, else 0` | Introduces non-linearity, solves vanishing gradient for positive values. Most common activation in deep networks. |
| **Sigmoid Activation** | Activation Functions | `σ(x) = 1/(1 + e^(-x))`, derivative: `σ'(x) = σ(x)(1 - σ(x))` | Maps to [0,1], useful for probabilities. Used in binary classification and gates. Can suffer from saturation. |
| **Tanh Activation** | Activation Functions | `tanh(x) = (e^x - e^(-x))/(e^x + e^(-x))`, derivative: `1 - tanh²(x)` | Maps to [-1,1], zero-centered (better than sigmoid). Used in RNNs. Still can saturate. |
| **Softmax Function** | Activation Functions | `softmax(x_i) = e^(x_i) / Σ_j e^(x_j)`, constraint: `Σ_i softmax(x_i) = 1` | Converts logits to probability distribution. Essential for multi-class classification. Ensures valid probability outputs. |
| **Forward Pass Composition** | Forward Pass | `ŷ = f_L ∘ f_(L-1) ∘ ... ∘ f_1(x)` where `f_l = σ_l(W_l · + b_l)` | Describes how data flows through network layers. Each layer applies transformation then activation. |
| **Chain Rule** | Backpropagation | `∂L/∂W_l = ∂L/∂h_l · ∂h_l/∂W_l` | Fundamental to computing gradients. Allows gradient flow from loss through all layers. Enables automatic differentiation. |
| **Gradient Flow** | Backpropagation | `∂L/∂h_(l-1) = ∂L/∂h_l · ∂h_l/∂h_(l-1)` | Propagates error signals backward. Multiplies gradients at each layer. Can vanish/explode without proper design. |
| **Mean Squared Error** | Loss Functions | `L = (1/n)Σ_i (y_i - ŷ_i)²` | Measures average squared difference. Used for regression tasks. Penalizes large errors more than small ones. |
| **Binary Cross-Entropy** | Loss Functions | `L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]` | Measures probability distribution mismatch. Used for binary classification. Maximizes log-likelihood of correct class. |
| **Cross-Entropy** | Loss Functions | `L = -Σ_i y_i log(ŷ_i)` | Generalization for multi-class. Minimizes KL divergence between true and predicted distributions. Standard for classification. |
| **Gradient Descent** | Optimization | `θ_(t+1) = θ_t - α·∇_θ L(θ_t)` where `α` is learning rate | Basic optimization algorithm. Updates parameters in direction of negative gradient. Foundation for all optimizers. |
| **Adam Optimizer** | Optimization | `m_t = β₁·m_(t-1) + (1-β₁)·g_t`, `v_t = β₂·v_(t-1) + (1-β₂)·g_t²`, `θ_(t+1) = θ_t - α·(m̂_t)/(√(v̂_t) + ε)` | Adaptive learning rates with momentum. Combines benefits of momentum and RMSprop. Most popular optimizer for deep learning. |
| **Convolution Operation** | Convolution Operations | `(I * K)[i,j] = Σ_m Σ_n I[i-m, j-n] · K[m,n]` | Extracts local patterns via sliding filter. Enables translation invariance. Core of CNNs for spatial feature extraction. |
| **Cross-Correlation** | Convolution Operations | `(I ⋆ K)[i,j] = Σ_m Σ_n I[i+m, j+n] · K[m,n]` | What PyTorch actually implements. Same as convolution without kernel flip. Efficient and mathematically equivalent for learned filters. |
| **Max Pooling** | Pooling Layers | `output[i,j] = max{I[m,n] : (m,n) ∈ pool_window(i,j)}` | Selects maximum in window. Provides translation invariance. Reduces spatial dimensions while preserving important features. |
| **Average Pooling** | Pooling Layers | `output[i,j] = (1/|W|) Σ_{(m,n)∈W} I[m,n]` | Averages values in window. Smooths features. Alternative to max pooling, less sensitive to outliers. |
| **Recurrent State Update** | Recurrent Layers | `h_t = tanh(W_hh · h_(t-1) + W_xh · x_t + b_h)` | Maintains memory across time steps. Enables sequential processing. Captures temporal dependencies. |
| **Backpropagation Through Time** | Gradient Flow in Sequences | `∂L/∂h_t = ∂L/∂y_t · W_hy + ∂L/∂h_(t+1) · W_hh` | Unfolds RNN to compute gradients. Multiplies same weight matrix repeatedly. Causes vanishing/exploding gradients. |
| **LSTM Forget Gate** | Gating Mechanisms | `f_t = σ(W_f · [h_(t-1), x_t] + b_f)` | Controls what information to discard from cell state. Sigmoid outputs [0,1] for gating. Allows selective forgetting. |
| **LSTM Cell State Update** | Gating Mechanisms | `C_t = f_t ⊙ C_(t-1) + i_t ⊙ C̃_t` | Additive update prevents gradient vanishing. Multiplicative gates control information flow. Enables long-term memory. |
| **GRU Update Gate** | Gating Mechanisms | `h_t = (1 - z_t) ⊙ h_(t-1) + z_t ⊙ h̃_t` | Simpler than LSTM. Combines forget and input gates. Similar performance with fewer parameters. |
| **Scaled Dot-Product Attention** | Self-Attention Mechanism | `Attention(Q,K,V) = softmax(QK^T / √d_k) · V` | Computes weighted combination of values based on query-key similarity. √d_k prevents softmax saturation. Core of Transformers. |
| **Multi-Head Attention** | Multi-Head Attention | `MultiHead(Q,K,V) = Concat(head_1, ..., head_h)W_O` | Parallel attention mechanisms. Captures different types of relationships. Allows model to attend to multiple patterns simultaneously. |
| **Sinusoidal Positional Encoding** | Positional Encoding | `PE_(pos, 2i) = sin(pos / 10000^(2i/d_model))`, `PE_(pos, 2i+1) = cos(pos / 10000^(2i/d_model))` | Injects position information without learned parameters. Allows extrapolation to longer sequences. Fixed pattern based on frequencies. |
| **Layer Normalization** | Layer Normalization | `LN(x) = γ ⊙ (x - μ)/σ + β` where `μ = mean(x)`, `σ = std(x)` | Normalizes across features per sample. Stabilizes training. Used in Transformers. Independent of batch size. |
| **Residual Connection** | Residual/Skip Connections | `y = F(x, {W_i}) + x` | Enables identity mapping. Easier optimization for deep networks. Allows gradient flow through addition. Solves degradation problem. |
| **Batch Normalization** | Batch Normalization | `BN(x) = γ ⊙ (x - μ_B)/√(σ_B² + ε) + β` where `μ_B = (1/m)Σ_i x_i` | Normalizes across batch dimension. Reduces internal covariate shift. Enables higher learning rates. Stabilizes deep network training. |
| **Transposed Convolution** | Upsampling | `(I * K^T)[i,j]` inverse of convolution | Increases spatial dimensions. Used in decoders. Allows learned upsampling. Alternative to interpolation. |
| **Bilinear Interpolation** | Upsampling | `f(x,y) = Σ_i Σ_j f(i,j) · w_i(x) · w_j(y)` | Weighted average of nearest neighbors. Smooth upsampling. Non-learned but differentiable. |
| **Minimax Game Objective** | Adversarial Training | `min_G max_D V(D,G) = E[log D(x)] + E[log(1 - D(G(z)))]` | Competitive training between generator and discriminator. Finds Nash equilibrium. Generator learns to fool discriminator. |
| **Adversarial Loss** | Adversarial Training | `L_D = -[log D(x) + log(1 - D(G(z)))], L_G = -log D(G(z))` | Discriminator maximizes probability of correctly classifying. Generator minimizes probability of being detected as fake. |
| **Encoder-Decoder Mapping** | Encoder-Decoder Architecture | `z = Encoder(x)`, `x̃ = Decoder(z)` where `z ∈ ℝ^m`, `m < n` | Compresses input to latent representation. Reconstructs from compressed space. Learns efficient representations. |
| **ELBO (Evidence Lower Bound)** | Variational Inference | `log p(x) ≥ E_q[log p_θ(x|z)] - KL(q_φ(z\|x) \|\| p(z))` | Lower bound on data likelihood. Splits into reconstruction and regularization terms. Enables variational training. |
| **KL Divergence (Gaussian)** | KL Divergence | `KL(N(μ, σ²) \|\| N(0,1)) = -½Σ_i [1 + log σ_i² - μ_i² - σ_i²]` | Measures difference between distributions. Regularizes latent space in VAE. Encourages smooth, structured latent space. |
| **Reparameterization Trick** | Reparameterization Trick | `z = μ + σ ⊙ ε` where `ε ~ N(0,I)` | Makes sampling differentiable. Allows gradient flow through stochastic operations. Essential for VAE training. |
| **Patch Embedding** | Patch Embeddings | `z_p = x_p W_E + b_E` where `x_p ∈ ℝ^(P²·C)`, `z_p ∈ ℝ^d_model` | Converts image patches to tokens. Enables vision Transformers. Treats images as sequences of patches. |
| **Dice Loss** | Segmentation Loss | `L_Dice = 1 - (2\|pred ∩ gt\|)/(\|pred\| + \|gt\|)` | Measures overlap between prediction and ground truth. Used for segmentation tasks. Handles class imbalance. |
| **IoU (Intersection over Union)** | Segmentation Metrics | `IoU = \|pred ∩ gt\| / \|pred ∪ gt\|` | Measures overlap ratio. Standard metric for object detection/segmentation. Ranges from 0 to 1. |

---

## How to Use This Document

1. **Table 1**: When choosing a project, find an architecture that matches your problem space, or pick a mini-project idea that interests you.

2. **Table 2**: When implementing, quickly find which PyTorch modules to use for each fundamental topic. See which architectures use the same concepts.

3. **Table 3**: When studying, understand the mathematical foundation behind each PyTorch operation. Connect formulas to their purpose in deep learning.

This document serves as a quick reference guide - for detailed explanations and context, always refer back to `ARCHITECTURES.md`.


# Learning Roadmap

A structured progression path through deep learning architectures and building blocks.

## Learning Philosophy

This roadmap progresses from foundational concepts to advanced architectures. Each architecture builds on previous concepts while introducing new building blocks. Complete projects for each architecture before moving to the next.

**Mathematical Understanding**: For each building block concept, understand both the PyTorch implementation AND the underlying mathematics. See `ARCHITECTURES.md` for detailed mathematical formulations - each building block includes formulas, PyTorch operations, and key mathematical properties. This dual understanding (code + math) is essential for truly mastering deep learning.

---

## Phase 1: Fundamentals (Weeks 1-2)

### 1. MLP (Multi-Layer Perceptron)
**Goal**: Understand the basic mechanics of neural networks

**What you'll master:**
- Forward and backward propagation
- Activation functions and their purposes
- Loss functions and optimization basics
- Training loop structure

**Project Focus Areas:**
- Binary/multi-class classification
- Regression problems
- Simple pattern recognition

**Next**: Once comfortable with training loops and backprop, move to CNNs.

---

## Phase 2: Specialized Architectures (Weeks 3-5)

### 2. CNN (Convolutional Neural Network)
**Goal**: Master spatial feature extraction

**What you'll master:**
- Convolutional operations (the heart of vision models)
- Pooling for spatial hierarchy
- Understanding feature maps

**Builds on**: Linear layers, activations, training loops from MLP

**Project Focus Areas:**
- Image classification
- Basic computer vision tasks
- Understanding what CNNs learn

**Next**: After mastering spatial processing, explore sequential data.

### 3. RNN (Recurrent Neural Network)
**Goal**: Understand sequential processing

**What you'll master:**
- Handling sequences and time dependencies
- Hidden states and context
- Sequential data flow

**Builds on**: All MLP concepts, adds temporal dimension

**Project Focus Areas:**
- Time series prediction
- Simple text processing
- Sequential pattern learning

**Next**: RNNs have limitations - learn how LSTM/GRU solve them.

### 4. LSTM/GRU
**Goal**: Master long-term dependencies in sequences

**What you'll master:**
- Gating mechanisms
- Solving vanishing gradient problem
- Advanced sequence modeling

**Builds on**: RNN concepts, understanding of gradient flow

**Project Focus Areas:**
- Language modeling
- Sentiment analysis
- Machine translation basics

**Next**: Understand the attention mechanism that revolutionized NLP.

---

## Phase 3: Modern Architectures (Weeks 6-8)

### 5. Transformer
**Goal**: Master attention-based architectures

**What you'll master:**
- Self-attention mechanism (foundation of modern AI)
- Multi-head attention
- Positional encodings
- Layer normalization

**Builds on**: Sequence modeling, embeddings, normalization concepts

**Project Focus Areas:**
- Machine translation
- Text generation
- Sequence-to-sequence tasks

**Next**: See how these concepts apply to other domains.

### 6. ResNet (Residual Network)
**Goal**: Master deep network training and skip connections

**What you'll master:**
- Residual blocks and skip connections
- Batch normalization
- Training very deep networks
- Residual learning principle

**Builds on**: CNN foundations, understanding of training challenges

**Project Focus Areas:**
- Deep image classification
- Transfer learning
- Understanding network depth

**Next**: Learn encoder-decoder patterns for dense predictions.

---

## Phase 4: Advanced Patterns (Weeks 9-11)

### 7. U-Net
**Goal**: Master encoder-decoder with skip connections

**What you'll master:**
- Encoder-decoder architecture
- Skip connections for detail preservation
- Dense prediction tasks
- Upsampling techniques

**Builds on**: CNN, ResNet (skip connections), encoder-decoder pattern

**Project Focus Areas:**
- Image segmentation
- Medical imaging
- Dense prediction tasks

**Next**: Explore generative models.

### 8. Autoencoder / VAE
**Goal**: Master unsupervised learning and latent spaces

**What you'll master:**
- Encoder-decoder for compression
- Latent representations
- Variational inference (VAE)
- Unsupervised feature learning

**Builds on**: Encoder-decoder pattern, understanding of latent spaces

**Project Focus Areas:**
- Dimensionality reduction
- Image denoising
- Anomaly detection
- Learning representations

**Next**: Understand adversarial training for generation.

### 9. GAN (Generative Adversarial Network)
**Goal**: Master adversarial training and generation

**What you'll master:**
- Adversarial training dynamics
- Generator and discriminator design
- Minimax optimization
- Generative modeling

**Builds on**: CNN, encoder-decoder, advanced training techniques

**Project Focus Areas:**
- Image generation
- Creative applications
- Understanding adversarial training

**Next**: Combine modern architectures.

---

## Phase 5: Cutting-Edge (Weeks 12+)

### 10. Vision Transformer (ViT)
**Goal**: Understand Transformers for vision

**What you'll master:**
- Applying attention to vision
- Patch embeddings
- Hybrid architectures
- Modern vision architectures

**Builds on**: Transformer, CNN, understanding of both domains

**Project Focus Areas:**
- Image classification with Transformers
- Comparing ViT vs CNN
- Transfer learning with Transformers

**Next**: You're ready for specialized architectures and research!

---

## Learning Tips

### For Each Architecture:

1. **Study First**: Read papers/blog posts about the architecture
2. **Understand Math**: Review mathematical foundations in `ARCHITECTURES.md` - understand formulas, derivatives, and PyTorch connections
3. **Implement**: Build it from scratch or with PyTorch
4. **Train**: Run it on a dataset and observe training
5. **Analyze**: Visualize what the model learns
6. **Experiment**: Try variations and hyperparameters
7. **Document**: Write up your findings

### Progress Tracking:

- [ ] MLP - Completed project: ___________
- [ ] CNN - Completed project: ___________
- [ ] RNN - Completed project: ___________
- [ ] LSTM/GRU - Completed project: ___________
- [ ] Transformer - Completed project: ___________
- [ ] ResNet - Completed project: ___________
- [ ] U-Net - Completed project: ___________
- [ ] Autoencoder/VAE - Completed project: ___________
- [ ] GAN - Completed project: ___________
- [ ] Vision Transformer - Completed project: ___________

### Concept Mastery:

Track which building blocks you've used and understood:
- Keep notes on each new concept as you encounter it
- Identify which concepts appear in multiple architectures
- Practice implementing building blocks independently

### Project Selection Guidelines:

**For Each Architecture:**
- Start simple, then increase complexity
- Choose datasets that highlight the architecture's strengths
- Compare with simpler alternatives when possible
- Document hyperparameters and decisions

**Good Projects:**
- ✅ Clear problem that fits the architecture
- ✅ Accessible dataset
- ✅ Measurable success criteria
- ✅ Opportunities to experiment

**Avoid:**
- ❌ Projects too complex for current skill level
- ❌ Datasets too large for local training (start small)
- ❌ Projects that don't showcase architecture strengths

---

## Next Steps After Completing All

Once you've completed projects for all architectures:

1. **Combine Architectures**: Build hybrid models (e.g., CNN + Transformer)
2. **Explore Specialized Areas**: 
   - Object Detection (YOLO, Faster R-CNN)
   - Segmentation (Mask R-CNN)
   - Modern LLMs (GPT variants)
   - Diffusion Models (Stable Diffusion)
3. **Research Papers**: Read and implement recent SOTA architectures
4. **Contribute**: Apply these skills to real-world problems

---

## Recommended Resources

- **PyTorch Documentation**: Official tutorials for each concept
- **Papers**: Original papers for each architecture
- **Blog Posts**: Distill.pub, Towards Data Science for explanations
- **Courses**: Fast.ai, Deep Learning Specialization

Good luck on your learning journey!


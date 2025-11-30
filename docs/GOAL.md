# Project Goal

## Purpose

This is a **learning repository** for mastering deep learning building blocks through hands-on implementation projects. The goal is to systematically learn foundational architectures and their core concepts, building a solid foundation to advance to more complex deep learning architectures.

## Approach

**Architecture-First Learning**: The repository is organized around **10 foundational deep learning architectures**, each mapping to specific building block concepts (e.g., convolutions, attention, normalization, skip connections).

**Mathematical Foundations**: Each building block includes detailed mathematical formulations alongside PyTorch implementations. For example, "Linear Layer" maps to the mathematical linear transformation `y = Wx + b`, with formulas, derivatives, and PyTorch connections clearly explained.

**Project-Based Practice**: For each architecture, the user identifies and works on mini-projects to reinforce understanding of the building blocks introduced by that architecture.

## Key Architecture Mappings

Each architecture teaches specific building blocks:
- **MLP**: Linear layers, activations, training loops
- **CNN**: Convolutions, pooling, spatial feature extraction
- **RNN/LSTM**: Sequential processing, gating mechanisms
- **Transformer**: Attention mechanisms, positional encoding
- **ResNet**: Skip connections, batch normalization, deep training
- **U-Net**: Encoder-decoder, skip connections for dense prediction
- **GAN**: Adversarial training, generator-discriminator dynamics
- **Autoencoder/VAE**: Latent spaces, variational inference
- **Vision Transformer**: Applying attention to vision tasks

See `ARCHITECTURES.md` for complete mapping details.

## Repository Structure

- **`ARCHITECTURES.md`**: Comprehensive mapping of architectures to building block concepts
- **`LEARNING_ROADMAP.md`**: Structured progression path from basic to advanced
- **`projects/`**: Directory where user adds their mini-project implementations
- **`projects/TEMPLATE.md`**: Template for documenting projects

## For AI Agents / Coding Assistants

**Context**: This is a learning project. The user is working through architectures systematically, implementing mini-projects to master each building block.

**When helping with code:**
- Focus on educational clarity and understanding building blocks
- Reference which architecture and concepts are being learned
- Connect PyTorch operations to their mathematical foundations (see `ARCHITECTURES.md`)
- Suggest projects that highlight the architecture's strengths
- Emphasize understanding over just making code work - explain both implementation and underlying math

**Current state**: The repository contains the learning framework/structure. Individual project implementations are added by the user as they progress through architectures.

**Goal alignment**: Any code or projects should reinforce understanding of deep learning building blocks and prepare for advanced architectures.


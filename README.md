# Generative AI – Concepts, Architectures and Implementations

A collection of practical implementations and experiments covering fundamental Generative AI architectures, deep learning models, diffusion models and Large Language Models (LLMs), primarily using Python and PyTorch.

This repository documents the study and implementation of various Generative AI techniques, ranging from foundational generative models such as GANs and VAEs to diffusion-based models and Transformer-based language models.

The primary objective is to understand the underlying mathematical concepts, explore model architectures, implement their core components, conduct experiments and analyse their performance using appropriate evaluation metrics.

## Topics Covered

| No. | Topic | Key Concepts |
|---|---|---|
| 01 | Generative Adversarial Networks (GANs) | Generator, Discriminator, DCGAN, Conditional GAN, Latent Space Traversal, FID |
| 02 | Variational Autoencoders (VAE and VQ-VAE) | Latent Representations, KL Divergence, Reconstruction Loss, Vector Quantization, GMM |
| 03 | Denoising Diffusion Probabilistic Models (DDPM) | Forward Diffusion, Reverse Denoising, Noise Scheduling, U-Net, Image Generation |
| 04 | Denoising Diffusion Implicit Models (DDIM) | Faster Sampling, Classifier Guidance, DDIM Inversion, Latent Interpolation |
| 05 | U-Net Architecture | Encoder–Decoder Architecture, Skip Connections, Feature Extraction, Image Segmentation |
| 06 | GPT from Scratch | Tokenization, Self-Attention, Transformer Architecture, Autoregressive Language Modelling |

## Repository Structure

```text
Generative-AI/
│
├── README.md
│
├── 01-GAN/
│   ├── implementation.py
│   └── DESCRIPTION.md
│
├── 02-VAE-VQ-VAE/
│   ├── implementation.py
│   └── DESCRIPTION.md
│
├── 03-DDPM/
│   ├── implementation.py
│   └── DESCRIPTION.md
│
├── 04-DDIM/
│   ├── implementation.py
│   └── DESCRIPTION.md
│
├── 05-U-Net/
│   ├── implementation.py
│   └── DESCRIPTION.md
│
└── 06-GPT-from-Scratch/
    ├── implementation.py
    └── DESCRIPTION.md
```

Each topic has a dedicated directory containing:

- **implementation.py:** Python implementation of the corresponding architecture and experiments.
- **DESCRIPTION.md:** Detailed documentation covering the objective, problem statement, theoretical background, methodology, implementation approach, experiments and observations.

## Concepts and Implementations

### 1. Generative Adversarial Networks (GANs)

Exploring adversarial training through two competing neural networks: a Generator and a Discriminator.

Topics include:
- Deep Convolutional GAN (DCGAN).
- Conditional GAN (cGAN).
- Generator and Discriminator loss functions.
- Latent space exploration and interpolation.
- Image generation and evaluation using Fréchet Inception Distance (FID).

### 2. Variational Autoencoders (VAE and VQ-VAE)

Exploring probabilistic generative modelling and learning meaningful latent representations.

Topics include:
- Encoder and Decoder architectures.
- Latent variable modelling.
- Reconstruction and KL divergence losses.
- Discrete latent representations using Vector Quantization.
- Classification using learned latent representations.
- Gaussian Mixture Models (GMM) for latent sampling.

### 3. Denoising Diffusion Probabilistic Models (DDPM)

Understanding diffusion-based image generation through iterative noise addition and denoising.

Topics include:
- Forward diffusion process.
- Reverse diffusion process.
- Noise scheduling.
- U-Net-based noise prediction.
- Conditional image generation.
- Generation quality evaluation using FID.
- Diffusion in VQ-VAE latent space.

### 4. Denoising Diffusion Implicit Models (DDIM)

Exploring faster sampling strategies and improvements over conventional DDPM sampling.

Topics include:
- DDIM sampling.
- Classifier-guided diffusion.
- DDPM and DDIM comparison.
- DDIM inversion.
- Latent interpolation and image generation.

### 5. U-Net Architecture

Understanding an encoder–decoder architecture widely used in image segmentation and as a denoising backbone in diffusion models.

Topics include:
- Contracting and expansive paths.
- Convolutional blocks.
- Max-pooling and upsampling.
- Skip connections.
- Feature map dimensionality.
- Pixel-wise image segmentation.

### 6. GPT from Scratch

Understanding the foundational components of autoregressive Large Language Models through a miniature GPT-style implementation.

Topics include:
- Text preprocessing and tokenization.
- Token and positional embeddings.
- Self-attention mechanisms.
- Transformer blocks.
- Autoregressive language modelling.
- Model training, inference and text generation.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Image Processing | OpenCV, PIL |
| Numerical Computing | NumPy |
| Data Visualization | Matplotlib |
| Model Evaluation | FID and task-specific evaluation metrics |
| Development Environment | Google Colab, Jupyter Notebook |

## Learning Objectives

Through these implementations and experiments, the repository aims to:

- Understand the mathematical foundations of generative models.
- Implement neural network architectures using PyTorch.
- Explore different latent representation learning techniques.
- Understand image generation using GANs and diffusion models.
- Analyse the role of U-Net in image processing and diffusion architectures.
- Understand Transformer-based architectures and autoregressive language modelling.
- Compare model behaviour through experiments, visualizations and evaluation metrics.

## Future Scope

The concepts explored in this repository will serve as a foundation for further experimentation and development in:

- Advanced diffusion models and image generation.
- Vision Transformers (ViT) and multimodal learning.
- Retrieval-Augmented Generation (RAG).
- LLM-based applications and AI agents.
- Generative AI-powered computer vision systems.

## Author

**Samarth V. Dwivedi**

Computer Science / Information Technology Undergraduate

Areas of Interest: Generative AI, Deep Learning, Computer Vision, Large Language Models and AI Engineering.

---

This repository is a continuously evolving collection of implementations, experiments and technical explorations in Generative AI.

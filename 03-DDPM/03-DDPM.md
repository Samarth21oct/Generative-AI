# Denoising Diffusion Probabilistic Models (DDPM)

## Objective
Implement a Denoising Diffusion Probabilistic Model (DDPM) using PyTorch, understand its forward and reverse diffusion processes, and evaluate image generation in both pixel space and the latent space of a previously trained VQ-VAE.

## Problem Statement
Train a DDPM on the provided dataset of 5,400 animal images across 90 classes, resized to 128 × 128 pixels. Generate images by progressively denoising random noise, evaluate the generated samples using FID, and repeat the experiment using the latent space of the VQ-VAE from the preceding project.

## Theoretical Background

Diffusion models learn to generate data by reversing a gradual noising process.

### Forward Diffusion
The forward process progressively adds Gaussian noise to a data sample over a sequence of time steps. After sufficient steps, the sample approaches a noise distribution.

### Reverse Diffusion
A neural network learns to estimate the noise added at a given time step. Starting from random noise, the model repeatedly removes predicted noise to produce a generated sample.

### Noise Prediction Network
The project uses a U-Net as the denoising network. The network receives a noisy image and a time-step representation and predicts the noise component.

### Latent-Space Diffusion
Instead of applying diffusion directly to image pixels, the process can be performed on latent representations produced by a VQ-VAE. The decoder then maps generated latents back to image space.

## Methodology
1. Load the provided dataset and resize images to 128 × 128 pixels.
2. Prepare the diffusion noise schedule and forward-noising process.
3. Implement the U-Net noise-prediction network.
4. Train the DDPM using the prescribed training configuration.
5. Plot the U-Net training-loss curve.
6. Generate images by running the reverse diffusion process.
7. Display a 10 × 10 grid of generated images.
8. Compute FID using 1,000 real and 1,000 generated samples, as specified.
9. Encode images into the latent space of the VQ-VAE trained in the previous project.
10. Train a DDPM in that latent space, generate latent samples, decode them, and evaluate the results using FID and visualizations.

## Experiments and Evaluation
The project requires:
- Training-loss visualization.
- A 10 × 10 grid of generated images.
- FID evaluation in pixel space.
- DDPM training and generation in VQ-VAE latent space.
- FID and generated-image visualizations for latent-space diffusion.

## Observations
Document the actual training behaviour, generated image quality, FID values, and differences between pixel-space and latent-space diffusion. Discuss computational cost and any limitations observed during training or sampling.

> **Results note:** Populate this section with actual notebook outputs and measurements. Do not assume that latent-space diffusion is better; support any comparison with observed results.

## Tools and Technologies
- Python
- PyTorch
- NumPy
- Matplotlib
- TorchMetrics or the FID implementation used in the notebook
- Google Colab / Jupyter Notebook

## Dataset
The project specifies a dataset containing 5,400 animal images across 90 classes, resized to 128 × 128 pixels. Refer to the original provided dataset source and its terms of use.

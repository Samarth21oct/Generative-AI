# Variational Autoencoders (VAE) and Vector-Quantized VAE (VQ-VAE)

## Objective
Implement VAE and VQ-VAE models using PyTorch, study their latent representations, generate and reconstruct images, and evaluate the usefulness of learned representations for classification and sampling.

## Problem Statement
Using the provided dataset of 5,400 animal images across 90 classes, implement a vanilla VAE and a VQ-VAE. Analyse reconstruction and generation quality, compare latent representations, and investigate classification using features extracted from the learned latent spaces.

## Theoretical Background

### Variational Autoencoder
A VAE is a probabilistic generative model with two main components:

- **Encoder:** maps an input image to the parameters of a latent probability distribution.
- **Decoder:** reconstructs an image from a sampled latent vector.

The model is trained using a combination of reconstruction loss and a regularization term based on KL divergence. The KL term encourages the approximate posterior distribution to remain close to a chosen prior.

The reparameterization trick enables sampling while allowing gradients to propagate through the latent-variable operation during training.

### Vector-Quantized VAE
VQ-VAE uses a discrete latent representation. Encoder outputs are mapped to entries in a learned codebook through vector quantization. The decoder reconstructs the input from the quantized representation.

### Latent-Space Classification and Sampling
Latent vectors can be used as compact features for downstream classification. A Gaussian Mixture Model (GMM) can also be fitted to latent vectors, sampled, and used to generate images through the decoder.

## Methodology
1. Load the provided dataset and resize images to 128 × 128 pixels.
2. Implement a vanilla VAE with an encoder and decoder.
3. Experiment with different numbers of latent samples used during training, as specified in the project.
4. Track reconstruction/likelihood loss, KL loss, and their combined objective.
5. Visualize 10 × 10 grids of reconstructions and generated images.
6. Compute FID using 1,000 generated images.
7. Train a CNN classifier on the image dataset and evaluate it on the test set.
8. Extract latent representations from the trained VAE and train an MLP classifier using those representations.
9. Implement VQ-VAE and extract its discrete latent representations.
10. Train and evaluate a classifier using VQ-VAE latent features.
11. Fit a GMM to the VAE latent vectors, sample new latent vectors, and decode them into images.

## Experiments and Evaluation
The project includes:
- Effect of latent-sample count on VAE training.
- Reconstruction and generation quality.
- Likelihood, KL-divergence, and total-loss curves.
- FID evaluation.
- CNN classification compared with MLP classification on VAE latent features.
- Classification using VQ-VAE latent features.
- Comparison of latent-space classification performance and model size.
- Image generation from GMM-sampled latent vectors.

## Observations
Use actual notebook results to discuss reconstruction quality, latent-space behaviour, the effect of the number of latent samples, classification performance and model size. Compare continuous VAE representations with discrete VQ-VAE representations, and describe the quality of images generated from GMM-sampled latents.

> **Results note:** Add actual plots, metric values, classifier results, and generated image grids after reviewing the notebook. Do not invent results.

## Tools and Technologies
- Python
- PyTorch
- NumPy
- Matplotlib
- Scikit-learn (for classification utilities and GMM, if used)
- Google Colab / Jupyter Notebook

## Dataset
The project specifies a dataset containing 5,400 animal images across 90 classes, resized to 128 × 128 pixels. Refer to the original provided dataset source and its terms of use.
# Denoising Diffusion Implicit Models (DDIM)

## Objective
Extend a previously trained DDPM by implementing classifier-guided conditional generation, DDIM sampling, and DDIM inversion with latent interpolation. Compare DDIM and DDPM generation quality using FID.

## Problem Statement
Using the same network trained for the DDPM project and the specified animal-image dataset, implement a DDIM sampler without additional training. Investigate classifier-guided generation and DDIM inversion, then compare generated samples and sampling behaviour.

## Theoretical Background

### DDPM and DDIM
DDPM generates samples through a sequence of reverse diffusion steps. DDIM provides a sampling formulation that can use fewer sampling steps while reusing a model trained with the DDPM objective.

### Classifier-Guided Diffusion
Classifier guidance uses gradients from a classifier to steer the diffusion sampling process toward a requested class. The classifier signal influences the denoising trajectory to encourage class-conditional generation.

### DDIM Inversion
DDIM inversion maps an image toward a corresponding noise or latent representation under the DDIM formulation. This makes it possible to explore transformations and interpolation between representations.

### Latent Interpolation
Given representations associated with two images, interpolation creates intermediate representations. Decoding or sampling from these intermediate representations can illustrate transitions between generated images.

## Methodology
1. Load the DDPM model trained in the previous project.
2. Reuse the trained network; do not perform additional DDPM training for the DDIM comparison.
3. Implement classifier-guided conditional generation.
4. Implement a DDIM sampler using the existing DDPM-trained network.
5. Generate samples using DDPM and DDIM and compare their visual quality.
6. Compute FID for the generated distributions as specified in the project.
7. Implement DDIM inversion for a pair of real images.
8. Obtain the corresponding inverted representations.
9. Perform linear interpolation between the two representations.
10. Visualize the generated images along the interpolation path.

## Experiments and Evaluation
The project investigates:
- Classifier-guided conditional image generation.
- DDPM versus DDIM generation quality using FID.
- Sampling behaviour and the effect of using fewer sampling steps.
- DDIM inversion of two real images.
- Visual results from linear interpolation between inverted representations.

## Observations
Record actual FID values, sampling-step counts, generation time if measured, and visual comparisons. Discuss whether DDIM provides a useful speed-quality trade-off in the experiment and describe the transitions observed during latent interpolation.

> **Results note:** Insert actual generated samples, interpolation grids, metric values, and conclusions from the notebook. Do not fabricate measurements.

## Tools and Technologies
- Python
- PyTorch
- NumPy
- Matplotlib
- Google Colab / Jupyter Notebook

## Dataset
The project specifies a dataset containing 5,400 animal images across 90 classes, resized to 128 × 128 pixels. Refer to the original provided dataset source and its terms of use.
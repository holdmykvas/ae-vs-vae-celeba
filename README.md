# Autoencoder vs Variational Autoencoder on CelebA

How do neural networks represent faces in a latent space? This project trains a conventional **autoencoder (AE)** and a **variational autoencoder (VAE)** on CelebA faces and compares how well they reconstruct images, how their latent spaces are organized, and whether they can generate new faces.

Built with **TensorFlow / Keras 3** in **Google Colab** (T4 GPU) as a project for the *Deep Learning in Python* course at PJATK.

## What's inside

- **Data:** 30,000 training and 5,000 test faces from CelebA (official splits, so test faces are of different people), centre-cropped and resized to 64×64×3.
- **Models:** a convolutional encoder (4 strided convolutions → latent code) and a mirrored decoder (4 transposed convolutions, sigmoid output). The AE and VAE share the same architecture; only the latent part differs.
  - **AE:** one latent point, trained with MSE.
  - **VAE:** outputs μ and log σ², samples z = μ + σ·ε (reparameterization trick), trained with BCE + β·KL (β = 1) via a custom `train_step`.
- **Experiment:** latent dimension 2, 16 and 64 for both models (6 models in total).
- **Evaluation:** test MSE per pixel, reconstructed examples, error histograms, 2D latent-space plots, VAE samples from N(0, I), decoding random points in the AE latent space, and per-dimension KL.

## Results

Test reconstruction error (MSE per pixel, 5,000 unseen faces):

| Latent dim | AE | VAE |
|---|---|---|
| 2  | 0.0370 | 0.0369 |
| 16 | 0.0154 | 0.0152 |
| 64 | **0.0081** | 0.0088 |

- A larger latent space reduces the reconstruction error about 4.5×; no overfitting was observed.
- The AE and VAE reconstruct equally well at 2 and 16 dimensions. At 64, the AE is about 8% better, which is the cost of the VAE's KL term.
- **Only the VAE generates realistic new faces** from random points z ~ N(0, I). Random points in the AE latent space decode into broken images, because its codes form an irregular shape with large empty gaps.
- The VAE's KL term keeps the codes in a compact cloud around zero (std ≈ 1.1 in 2D), while the AE's codes are uncentred (range −3.8 to 17.3).
- The 64-dim VAE switches off 6 of its 64 latent dimensions (58 active): it uses only as much of the latent space as it needs.

### Generation: VAE vs AE

New faces decoded from random points z ~ N(0, I) in the VAE latent space:

![VAE samples from N(0, I)](vae_samples.png)

The same idea with the plain AE: random points decode into broken images for 16 and 64 dimensions, even when they are sampled with the mean and std of the real codes:

![Decoding random points in the AE latent space](ae_random_points.png)

## How to run

1. Open `project4.ipynb` in Google Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Run all cells. The first run streams the CelebA subset from Hugging Face (`flwrlabs/celeba`, about 2 minutes) and trains the 6 models (about 20 minutes). Data and weights are cached on Google Drive, so later runs load in seconds.

## Data

[CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)

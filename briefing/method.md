# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces Scale-wise Distillation (SwD), a framework that distills a diffusion generator into a few-step model whose intermediate samples grow from low to high resolution during sampling. It also introduces a patch-level Maximum Mean Discrepancy loss in pretrained diffusion-model feature space.

## Approach

SwD assigns every few-step denoising timestep a non-decreasing latent scale. Sampling starts from low-resolution latent noise; each step predicts a clean latent, upsamples that clean prediction, and then re-noises it for the next timestep. Training samples adjacent scale pairs, downscales teacher-generated data in pixel space, encodes target-scale data with the VAE, noises an upsampled lower-scale latent, and trains the student to predict the target clean latent. The MMD loss noises fake and real latents, extracts intermediate teacher features, averages spatial tokens per image, and minimizes the squared distance between fake and real feature means.

## Main Claims

The primary claim is that progressive scale-wise few-step sampling provides large compute savings over full-resolution few-step sampling without sacrificing generation quality. Secondary claims are that clean-prediction upsampling before re-noising is the correct scale-transition strategy, and that the proposed patch-level MMD loss is an effective standalone or auxiliary distillation objective.

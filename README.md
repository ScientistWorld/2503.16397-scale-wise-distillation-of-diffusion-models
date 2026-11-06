# Scale-wise Distillation of Diffusion Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.16397"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.16397-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.16397](https://arxiv.org/abs/2503.16397) |
|:---|:---|
| **Domain** | Generative Modeling / Diffusion Distillation |
| **TL;DR** | SwD makes few-step diffusion sampling cheaper by progressively increasing latent resolution and distilling the transitions with feature-space MMD. |

## Summary

The paper argues that high-noise diffusion states do not need full spatial or temporal resolution because high frequencies are mostly masked. It proposes a single few-step generator that moves from low to high resolution by denoising, upsampling the clean prediction, and re-noising at the next timestep. A patch-level MMD loss computed in teacher diffusion features improves or stabilizes distillation. The reported large-scale results show faster image and video generation with similar or better automatic and human-evaluation quality.

## Problem

Can a few-step generative model reduce the computation spent at intermediate denoising stages while preserving the quality and high-frequency detail of the final generated samples?

## The paper's method

The paper introduces Scale-wise Distillation (SwD), a framework that distills a diffusion generator into a few-step model whose intermediate samples grow from low to high resolution during sampling. It also introduces a patch-level Maximum Mean Discrepancy loss in pretrained diffusion-model feature space.

## Key results of the paper

- SDXL-SwD reaches 4-step 1024px generation at 0.11 s/image in the paper, close to SDXL-Turbo latency while preserving stronger preference metrics.
- SD3.5-M-SwD and FLUX-SwD improve several COCO/MJHQ reward metrics over full-resolution few-step alternatives.
- Wan2.1-SwD reports 1.8 s/video versus 4.2 s/video for the comparable CausVid baseline, with similar or better reward scores.

## Run it

```bash
pip install sciworld
sw research 2503.16397 --mode innovate --agent claude-code
sw evaluate 2503.16397
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).


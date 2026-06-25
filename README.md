# Generation-based Deep Hashing Collision Attack

This repository provides the official research code for the paper **Generative Collision Attack on Deep Image Hashing**, published in **IEEE Transactions on Information Forensics and Security**.

- Paper: [Generative Collision Attack on Deep Image Hashing](https://doi.org/10.1109/TIFS.2025.3547566)
- DOI: [10.1109/TIFS.2025.3547566](https://doi.org/10.1109/TIFS.2025.3547566)
- Journal: [IEEE Transactions on Information Forensics and Security](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=10206)

The project implements generation-based collision attacks against image hashing systems. It trains hash-to-noise networks that map target hash codes to generator latent/noise vectors, then uses BigGAN or StyleGAN2 to synthesize images that collide with perceptual hashing, deep retrieval hashing, or face hashing models.

This repository is a cleaned GitHub version of the research code. Large datasets, trained checkpoints, generated outputs, and pretrained model weights are intentionally not included.

## Features

- Perceptual hashing attacks for CNNHash, PAHash, and TMCIH.
- Deep retrieval hashing attacks for CSQ, DSH, and HashNet.
- Face hashing attacks for OpenFace and FaceNet with StyleGAN2.
- Validation scripts for generated collision images.
- t-MAP, PR curve, Hamming distance, and HPSv2 scoring utilities.

## Citation

If you use this code or find this project helpful, please cite the associated paper:

```bibtex
@article{generative_collision_attack_2025,
  title   = {Generative Collision Attack on Deep Image Hashing},
  journal = {IEEE Transactions on Information Forensics and Security},
  year    = {2025},
  doi     = {10.1109/TIFS.2025.3547566},
  url     = {https://doi.org/10.1109/TIFS.2025.3547566}
}
```

## Repository Layout

```text
.
|-- Perceptual_*_BigGAN.py        # BigGAN attacks for perceptual hashing models
|-- Retrieval_*_BigGAN.py         # BigGAN attacks for retrieval hashing models
|-- Face_*_StyleGAN2*.py          # StyleGAN2 attacks for face hashing models
|-- val_*.py                      # Validation and image generation scripts
|-- calc_*.py                     # Metric calculation scripts
|-- draw_*.py                     # Plotting utilities
|-- network.py                    # Hash-to-noise and discriminator networks
|-- loss_func.py                  # Loss functions
|-- utils.py                      # Dataset, generator, scoring, and metric helpers
|-- models/                       # Hashing model definitions and bundled model code
|-- data/                         # Placeholder for datasets and evaluation images
|-- pretrain_models/              # Placeholder for pretrained hashing/generator weights
|-- checkpoints/                  # Placeholder for trained attack checkpoints
`-- output/                       # Placeholder for generated images and metrics
```

## Installation

Python 3.8 and a CUDA-enabled GPU are recommended. The original environment used PyTorch 1.11.0 with CUDA 11.3.

```bash
conda create -n gdha python=3.8
conda activate gdha
pip install -r requirements.txt
```

If your CUDA version is different, install the matching PyTorch build first from the official PyTorch instructions, then adjust or remove the `torch`, `torchvision`, and `torchaudio` lines in `requirements.txt`.

## Required External Assets

Place datasets and weights under the paths expected by the scripts before running experiments. The most common paths are:

| Path | Expected content |
| --- | --- |
| `data/ImageNet-50000/` | ImageNet subset for perceptual hashing experiments |
| `data/ImageNet-100labels-50000/` | ImageNet subset for retrieval hashing experiments |
| `data/NUS-WIDE/images/` | NUS-WIDE images for TMCIH experiments |
| `data/CelebA-10000/` | CelebA face images |
| `data/FFHQ-10000/` | FFHQ face images |
| `data/test/` | Target images and small evaluation sets |
| `data/val_CSQ/`, `data/val_DSH/`, `data/val_HashNet/` | Validation images, binary codes, and labels for t-MAP/PR evaluation |
| `pretrain_models/BigGAN/biggan-deep-128-pytorch_model.bin` | BigGAN weights |
| `pretrain_models/StyleGAN2/Gs.pth` | StyleGAN2 generator |
| `pretrain_models/CNNHash/Network-Options.pickle` and `Network-Parameters.pyt` | CNNHash checkpoint |
| `pretrain_models/PAHash/weights.pth` | PAHash checkpoint |
| `pretrain_models/TMCIH/options-and-config.pickle` and `tmcih.pth` | TMCIH checkpoint |
| `pretrain_models/CSQ/model_*.pt` | CSQ checkpoints |
| `pretrain_models/DSH/model_*.pt` | DSH checkpoints |
| `pretrain_models/HashNet/model_*.pt` | HashNet checkpoints |
| `pretrain_models/OpenFace/openface.pth` | OpenFace checkpoint |
| `pretrain_models/HPSv2/HPS_v2_compressed.pt` | HPSv2 scoring checkpoint |

Some metric scripts still contain local absolute paths from the original experiments. Search for `C:\\` or edit the `data_dir`, `data_path`, `image_list`, and checkpoint variables in the script you plan to run.

## Usage

Train a perceptual hashing collision model:

```bash
python Perceptual_CNNhash_BigGAN.py
python Perceptual_PAhash_BigGAN.py
python Perceptual_TMCIH_BigGAN.py
```

Train a retrieval hashing collision model:

```bash
python Retrieval_CSQ_BigGAN.py
python Retrieval_DSH_BigGAN.py
python Retrieval_HashNet_BigGAN.py
```

Train a face hashing collision model:

```bash
python Face_OpenFace_StyleGAN2.py
python Face_FaceNet_StyleGAN2.py
```

Generate or validate collision images after placing a trained attack checkpoint in `checkpoints/`:

```bash
python val_CSQ_100imgs.py
python val_DSH_100imgs.py
python val_HashNet_100imgs.py
python val_CNNhash_500imgs.py
python val_OpenFace_StyleGAN2.py
```

Compute metrics and draw curves:

```bash
python calc_t-MAP-HTNN.py
python calc_t-MAP-DHTA.py
python calc_t-MAP-SAAT.py
python draw_PR_curve.py
python draw_Hamming_curve.py
```

## Notes

- The code currently assumes CUDA in `utils.py` with `torch.device('cuda')`.
- `utils.py` loads BigGAN and StyleGAN2 at import time, so missing generator weights can cause imports to fail before `main()` runs.
- The scripts are research prototypes with experiment-specific constants. Update batch sizes, target image paths, hash dimensions, and checkpoint names for your own setup.
- Generated outputs and trained checkpoints are ignored by Git by default.

## License

No license file is included yet. Add a license before publishing if you want to define reuse permissions for the public repository.

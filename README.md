# DB-SUiT

Official PyTorch Implementation of Paper — 🧠 **Bridging Modalities on the Cortex: Surface-based MRI to PET Translation with Diffusion Bridge**

<!-- [Arxiv](https://arxiv.org/abs/XXXX.XXXXX) -->

<p align="center">
  <img src="archi_dbsuit.png" />
</p>



## Installation

1. Create environment: `conda env create -n dbsuit --file requirements.yaml`
2. Activate environment: `conda activate dbsuit`

## Data

Cortical data are represented on a regularly resampled icosphere (`ico5`, 10,242 vertices per hemisphere) obtained from [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/) surfaces. As we are not allowed to share our data, we provide the steps to process the data yourself.

Data for training, validation, and testing are stored in separate [Feather](https://arrow.apache.org/docs/python/feather.html) files (`<prefix>train.feather`, `<prefix>val.feather`, `<prefix>test.feather`), where each row is one subject with the following columns:

| Column | Description |
| --- | --- |
| `ID` | Unique subject/scan identifier |
| `mri_data` | Per-vertex MRI-derived cortical feature (e.g. cortical thickness), length 10,242 |
| `pet_data` | Per-vertex FDG-PET surface values, length 10,242 |
| `area_data` | Per-vertex surface area |
| `curv_data` | Per-vertex curvature |
| `sulc_data` | Per-vertex sulcal depth |
| `age`, `sex` | Demographics |
| `dx` | Diagnosis label |
| `fs_data` / `fs_data_volumes` | FreeSurfer-derived tabular features (full set / volume subset) |

The dataset paths are configured via `data_path` in `datasets/mri2pet_surface.py`. Intensity normalization ranges and the diagnosis mapping can be adjusted in the same file according to the employed dataset statistics.

The `fs_data` / `fs_data_volumes` columns hold the FreeSurfer-derived global and subcortical measurements used as tabular conditioning, summarized below.

**FreeSurfer-derived MRI surface and subcortical measurements used in this study**

| Category | Measures |
| --- | --- |
| Ventricular and CSF spaces | Lateral ventricle; inferior lateral ventricle; third ventricle; fourth ventricle; fifth ventricle; cerebrospinal fluid |
| Cerebellar structures | Cerebellar white matter; cerebellar cortex |
| Subcortical gray-matter structures | Thalamus; caudate; putamen; pallidum; hippocampus; amygdala; accumbens area; ventral diencephalon |
| Brainstem and other structures | Brainstem; optic chiasm; vessel volume; choroid plexus |
| Corpus callosum | Posterior; mid-posterior; central; mid-anterior; anterior corpus callosum |
| Global brain-volume measures | Segmented brain volume; cortical volume; cerebral white-matter volume; subcortical gray-matter volume; total gray-matter volume; supratentorial volume; supratentorial volume excluding ventricles; brain mask volume; estimated total intracranial volume |
| Normalized global measures | Segmented brain volume normalized by estimated total intracranial volume; brain mask volume normalized by estimated total intracranial volume |

## Usage

The package uses [PyTorch](https://pytorch.org). All hyper-parameters and conditioning options are set in `args.sh`, which is sourced by the training and testing scripts.

**Train:**
```bash
bash train_dbsuit.sh
```

**Test** (set `MODEL_PATH` to your checkpoint at the top of `test_dbsuit.sh`):
```bash
bash test_dbsuit.sh
```

The essential options (in `args.sh` / passed to `dbsuit_train.py` and `dbsuit_test.py`):

  - `UNET_TYPE` / `--unet_type`: backbone, one of `suit_S`, `suit_B`, `suit_L`.
  - `PRED` / `--pred_mode`: diffusion-bridge parameterization (`vp` by default).
  - `--image_size`: number of surface vertices (`10242` for `ico5`).
  - `--surface_cond_channels`: number of surface-geometry conditioning channels (area / curvature / sulcal depth).
  - `--use_fs_feat`, `--fs_feat_dim`, `--fs_conditioning_mode`: FreeSurfer feature conditioning.
  - `--use_topo_loss`, `--topo_loss_weight`: topology-aware gradient loss on the mesh.
  - `--data_dir`, `--dataset`: data location and dataset name (`mri2pet_surface`).
  - `--model_path` (test): path to the trained checkpoint used for sampling.

Training logs are written to [Weights & Biases](https://wandb.ai) and TensorBoard; checkpoints and generated surfaces are saved under `./workdir/<exp>/`.


## Acknowledgements

The codebase is inspired by [DDBM (Denoising Diffusion Bridge Models)](https://github.com/alexzhou907/DDBM), [Spherical U-Net](https://github.com/zhaofenqiang/Spherical_U-Net), and [surface-vision-transformers](https://github.com/metrics-lab/surface-vision-transformers). Thanks for their wonderful works.

If you find this repository useful, please consider giving a star 🌟 and citing the paper:

```bibtex
Coming soon
```

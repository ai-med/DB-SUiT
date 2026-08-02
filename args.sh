#!/bin/sh
BS=8
LR=0.0001

DIMS=1
DATASET_NAME='mri2pet_surface'
PRED='vp'
UNET_TYPE='suit_B'  # 'suit_S', 'suit_B', 'suit_L'

NGPU=1
DEBUG=False

# FreeSurfer feature conditioning
USE_FS_FEAT=True
FS_FEAT_DIM=38
FS_COND_MODE='both'  # 'add', 'cross_attn', or 'both'
FS_NUM_TOKENS=16

# Surface geometry conditioning (area, curvature, sulcal depth)
SURFACE_COND_CHANNELS=3

# Topology-aware loss
USE_TOPO_LOSS=True
TOPO_LOSS_WEIGHT=0.1

# Class-balanced loss weighting (inverse frequency)
USE_CLASS_WEIGHTS=False

SIGMA_MAX=80.0
SIGMA_MIN=0.002
SIGMA_DATA=0.2
COV_XY=0.025

DATA_DIR=""
NUM_CH=256
ATTN=32,16,8
SAMPLER=real-uniform
NUM_RES_BLOCKS=2
USE_16FP=False
ATTN_TYPE=flash

if [[ $DATASET_NAME == "mri2pet_surface" ]]; then
    DATASET=mri2pet_surface
    IMG_SIZE=10242
    EXP="m2psurface_${UNET_TYPE}"
    SAVE_ITER=500

else
    echo "Not supported"
    exit 1
fi

if  [[ $PRED == "ve" ]]; then
    EXP+="_ve"
    COND=concat
elif  [[ $PRED == "vp" ]]; then
    EXP+="_vp"
    COND=concat
    BETA_D=2
    BETA_MIN=0.1
    SIGMA_MAX=1
    SIGMA_MIN=0.0001
elif  [[ $PRED == "ve_simple" ]]; then
    EXP+="_ve_simple"
    COND=concat
elif  [[ $PRED == "vp_simple" ]]; then
    EXP+="_vp_simple"
    COND=concat
    BETA_D=2
    BETA_MIN=0.1
    SIGMA_MAX=1
    SIGMA_MIN=0.0001
else
    echo "Not supported"
    exit 1
fi

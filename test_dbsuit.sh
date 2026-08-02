#!/bin/sh
MODEL_PATH=./workdir/path/to/ckpt.pt
CHURN_STEP_RATIO=0.0
GUIDANCE=1.0
SPLIT=$6

source ./args.sh

TEST_SET='all'

N=50
GEN_SAMPLER=heun
BS=16
NGPU=1
ATTN_TYPE=flash
USE_16FP=False

IN_CH=1

# mpiexec --mca btl vader,self -n $NGPU 
python3 dbsuit_test.py --dims=$DIMS \
--exp=$EXP --save_syn_scans True --unet_type=$UNET_TYPE \
--test_set=$TEST_SET \
--in_channels $IN_CH \
--batch_size $BS --churn_step_ratio $CHURN_STEP_RATIO --steps $N --sampler $GEN_SAMPLER \
--model_path $MODEL_PATH --attention_resolutions $ATTN  --class_cond False --pred_mode $PRED \
${BETA_D:+ --beta_d="${BETA_D}"} ${BETA_MIN:+ --beta_min="${BETA_MIN}"}  \
${COND:+ --condition_mode="${COND}"} --sigma_data $SIGMA_DATA --sigma_max=$SIGMA_MAX --sigma_min=$SIGMA_MIN --cov_xy $COV_XY \
--dropout 0.1 --image_size $IMG_SIZE --num_channels $NUM_CH --num_head_channels 64 --num_res_blocks $NUM_RES_BLOCKS \
--resblock_updown True --use_fp16 $USE_16FP --attention_type $ATTN_TYPE --use_scale_shift_norm True \
--weight_schedule bridge_karras --data_dir=$DATA_DIR \
--dataset=$DATASET_NAME --rho 7 --upscale=False ${CH_MULT:+ --channel_mult="${CH_MULT}"} \
${UNET:+ --unet_type="${UNET}"} ${SPLIT:+ --split="${SPLIT}"} ${GUIDANCE:+ --guidance="${GUIDANCE}"} \
--use_fs_feat $USE_FS_FEAT --fs_feat_dim $FS_FEAT_DIM --fs_conditioning_mode $FS_COND_MODE --fs_num_tokens $FS_NUM_TOKENS \
--surface_cond_channels $SURFACE_COND_CHANNELS --stratified True



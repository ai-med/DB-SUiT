#!/bin/sh
DATASET_NAME=mri2pet_surface

CKPT=$3

source ./args.sh


FREQ_SAVE_ITER=200000000000
NGPU=1
ATTN_TYPE=flash
USE_16FP=False

IN_CH=1

python3 dbsuit_train.py --dims=$DIMS --exp=$EXP --debug=True --unet_type=$UNET_TYPE \
 --attention_resolutions $ATTN --class_cond False --use_scale_shift_norm True \
 --in_channels $IN_CH \
  --dropout 0.1 --ema_rate 0.9999 --batch_size $BS \
   --image_size $IMG_SIZE --lr $LR --num_channels $NUM_CH --num_head_channels 64 \
    --num_res_blocks $NUM_RES_BLOCKS --resblock_updown True ${COND:+ --condition_mode="${COND}"} ${MICRO:+ --microbatch="${MICRO}"} \
     --pred_mode=$PRED  --schedule_sampler $SAMPLER ${UNET:+ --unet_type="${UNET}"} \
    --use_fp16 $USE_16FP --attention_type $ATTN_TYPE --weight_decay 0.0 --weight_schedule bridge_karras \
     ${BETA_D:+ --beta_d="${BETA_D}"} ${BETA_MIN:+ --beta_min="${BETA_MIN}"}  \
      --data_dir=$DATA_DIR --dataset=$DATASET ${CH_MULT:+ --channel_mult="${CH_MULT}"} \
      --num_workers=8  --sigma_data $SIGMA_DATA --sigma_max=$SIGMA_MAX --sigma_min=$SIGMA_MIN --cov_xy $COV_XY \
      --save_interval_for_preemption=$FREQ_SAVE_ITER --save_interval=$SAVE_ITER ${CKPT:+ --resume_checkpoint="${CKPT}"} \
      --use_fs_feat $USE_FS_FEAT --fs_feat_dim $FS_FEAT_DIM --fs_conditioning_mode $FS_COND_MODE --fs_num_tokens $FS_NUM_TOKENS \
      --surface_cond_channels $SURFACE_COND_CHANNELS \
      --use_topo_loss $USE_TOPO_LOSS --topo_loss_weight $TOPO_LOSS_WEIGHT \
      --use_class_weights $USE_CLASS_WEIGHTS


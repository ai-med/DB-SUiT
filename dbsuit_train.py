"""
Train a diffusion bridge model for cortical surface MRI-to-PET translation.
"""

import argparse

from torch import nn

from dbsuit import dist_util, logger
from datasets import load_data
from dbsuit.resample import create_named_schedule_sampler
from dbsuit.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    sample_defaults,
    args_to_dict,
    add_dict_to_argparser,
    get_workdir
)
from dbsuit.train_util import TrainLoop

import torch.distributed as dist

from pathlib import Path

import wandb

from glob import glob
import os


def print_param_table(model: nn.Module, max_rows=20):
    rows = []
    total, trainable = 0, 0
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
        rows.append((name, tuple(p.shape), n, p.dtype, p.requires_grad))
    # pretty print (truncate if long)
    print(f"{'name':60} {'shape':20} {'#params':>12} {'dtype':10} {'grad?':6}")
    print("-"*15)
    for i, (name, shape, n, dtype, req) in enumerate(rows):
        if i==max_rows:
            print(f"... ({len(rows)-max_rows} more)")
            break
        print(f"{name:60} {str(shape):20} {n:12,d} {str(dtype):10} {str(req):6}")
    print("-"*15)
    print(f"Total params:     {total:,}")
    print(f"Trainable params: {trainable:,}")
    print(f"Non-trainable:    {total-trainable:,}")


def params_memory_mb(model):
    # parameter + optimizer state are separate; here we only count parameters
    bytes_per_elem = next(model.parameters()).element_size()
    total_elems = sum(p.numel() for p in model.parameters())
    return total_elems * bytes_per_elem / (1024**2)


def main(args):

    workdir = get_workdir(args.exp)
    Path(workdir).mkdir(parents=True, exist_ok=True)
    
    dist_util.setup_dist()
    logger.configure(dir=workdir)
    if dist.get_rank() == 0:
        name = args.exp if args.resume_checkpoint == "" else args.exp + '_resume'
        wandb.init(project="bridge", group=args.exp,name=name, config=vars(args), mode='online' if not args.debug else 'disabled')
        logger.log("creating model and diffusion...")
    
    # save args into txt file
    arg_file = os.path.join(workdir, 'args.txt')
    with open(arg_file, 'a') as f:
        for key, value in vars(args).items():
            f.write(f'{key}: {value}\n')
     

    data_image_size = args.image_size
    

    if args.resume_checkpoint == "":
        model_ckpts = list(glob(f'{workdir}/*model*[0-9].*'))
        if len(model_ckpts) > 0:
            max_ckpt = max(model_ckpts, key=lambda x: int(x.split('model_')[-1].split('.')[0]))
            if os.path.exists(max_ckpt):
                args.resume_checkpoint = max_ckpt
                if dist.get_rank() == 0:
                    logger.log('Resuming from checkpoint: ', max_ckpt)


    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.to(dist_util.dev())

    print_param_table(model)
    print(f"Model param memory ~ {params_memory_mb(model):.4f} MB")


    if dist.get_rank() == 0:
        wandb.watch(model, log='all')
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    
    if args.batch_size == -1:
        batch_size = args.global_batch_size // dist.get_world_size()
        if args.global_batch_size % dist.get_world_size() != 0:
            logger.log(
                f"warning, using smaller global_batch_size of {dist.get_world_size()*batch_size} instead of {args.global_batch_size}"
            )
    else:
        batch_size = args.batch_size
        
    if dist.get_rank() == 0:
        logger.log("creating data loader...")

    data, test_data = load_data(
        dims=args.dims,
        data_dir=args.data_dir,
        dataset=args.dataset,
        batch_size=batch_size,
        image_size=data_image_size,
        num_workers=args.num_workers,
    ) # here the test_data is validation data
    
    augment = None
        
    logger.log("training...")
    TrainLoop(
        model=model,
        diffusion=diffusion,
        train_data=data,
        test_data=test_data,
        batch_size=batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        test_interval=args.test_interval,
        save_interval=args.save_interval,
        save_interval_for_preemption=args.save_interval_for_preemption,
        resume_checkpoint=args.resume_checkpoint,
        workdir=workdir,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
        augment_pipe=augment,
        use_class_weights=args.use_class_weights,
        **sample_defaults()
    ).run_loop()


def create_argparser():
    defaults = dict(
        dims=2,
        data_dir="",
        dataset='mri2pet_surface',
        schedule_sampler="uniform",
        lr=1e-4,
        weight_decay=0.0,
        lr_anneal_steps=0,
        global_batch_size=2048,
        batch_size=-1,
        microbatch=-1,  # -1 disables microbatches
        ema_rate="0.9999",  # comma-separated list of EMA values
        log_interval=50,
        test_interval=500,
        save_interval=10000,
        save_interval_for_preemption=50000,
        resume_checkpoint="",
        exp='',
        use_fp16=False,
        fp16_scale_growth=1e-3,
        debug=True,
        num_workers=2,
        use_class_weights=False,
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    args = create_argparser().parse_args()
    main(args)

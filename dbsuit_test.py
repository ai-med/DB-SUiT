import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

from dbsuit import dist_util, logger
from dbsuit.script_util import model_and_diffusion_defaults, create_model_and_diffusion, add_dict_to_argparser, args_to_dict
from dbsuit.karras_diffusion import karras_sample

import pandas as pd

from datasets import load_data
from pathlib import Path


LABEL_MAP = {0: 'CN', 1: 'AD', 2: 'MCI'} # change according to your dataset labels


@torch.no_grad()
def test():
    args = create_argparser().parse_args()

    workdir = os.path.dirname(args.model_path)

    ## assume ema ckpt format: ema_{rate}_{steps}.pt
    split = args.model_path.split("_")
    step = int(split[-1].split(".")[0])

    file_nm = args.model_path.split("/")[-1]
    file_nm_split = file_nm.split("_")
    if file_nm_split[0] == 'model':
        sample_dir = Path(workdir)/f'sample_{step}_model_{args.test_set}/w={args.guidance}_churn={args.churn_step_ratio}_step={args.steps}'
    elif file_nm_split[0] == 'ema':        
        sample_dir = Path(workdir)/f'sample_{step}_ema_{args.test_set}/w={args.guidance}_churn={args.churn_step_ratio}_step={args.steps}_test'
    else:
        sample_dir = Path(workdir)/f'sample_{step}_{file_nm_split[0]}_{args.test_set}/w={args.guidance}_churn={args.churn_step_ratio}_step={args.steps}'
    dist_util.setup_dist()
    if dist.get_rank() == 0:
        sample_dir.mkdir(parents=True, exist_ok=True)

    logger.configure(dir=workdir)


    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys()),
    )
    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location="cpu")
    )
    model = model.to(dist_util.dev())

    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    logger.log("sampling...")

    test_loader = load_data(
        dims=args.dims,
        data_dir=args.data_dir,
        dataset=args.dataset,
        batch_size=args.batch_size,
        image_size=args.image_size,
        include_test=True,
        test_only=True,
        test_set=args.test_set,
        seed=args.seed,
        num_workers=args.num_workers,
    )


    args.num_samples = len(test_loader.dataset)


    if args.dataset == 'mri2pet_surface':

        all_real = []
        all_fake = []
        all_labels = []


        for data in test_loader:
            # data: (pet, mri, area, curv, sulc, dx, fs_feats, data_id)
            scan_ids = data[-1]

            labels = data[5]

            whole_real_scan = []
            whole_fake_scan = []
            whole_mri_scan = []


            x0_image = data[0]
            y0_image = data[1]

            x0 = x0_image.to(dist_util.dev()) * 2 - 1
            y0 = y0_image.to(dist_util.dev()) * 2 - 1

            model_kwargs = {'xT': y0}

            # Surface geometry conditions (area, curvature, sulcal depth)
            if args.surface_cond_channels > 0:
                cond_area = data[2].to(dist_util.dev()) * 2 - 1
                cond_curv = data[3].to(dist_util.dev()) * 2 - 1
                cond_sulc = data[4].to(dist_util.dev()) * 2 - 1
                if args.surface_cond_channels == 1:
                    model_kwargs['surface_cond'] = cond_area
                elif args.surface_cond_channels == 2:
                    model_kwargs['surface_cond'] = torch.cat([cond_area, cond_curv], dim=1)
                elif args.surface_cond_channels == 3:
                    model_kwargs['surface_cond'] = torch.cat([cond_area, cond_curv, cond_sulc], dim=1)

            # Pass FreeSurfer features if available
            fs_feats = data[6]
            if isinstance(fs_feats, torch.Tensor) and fs_feats.ndim >= 1:
                model_kwargs['tabular_data'] = fs_feats.to(dist_util.dev())

            sample, _, _ = karras_sample(
                diffusion,
                model,
                y0,
                steps=args.steps,
                model_kwargs=model_kwargs,
                device=dist_util.dev(),
                clip_denoised=args.clip_denoised,
                sampler=args.sampler,
                sigma_min=diffusion.sigma_min,
                sigma_max=diffusion.sigma_max,
                churn_step_ratio=args.churn_step_ratio,
                rho=args.rho,
                guidance=args.guidance
            )

            assert sample.shape == x0.shape, f"{sample.shape} != {x0.shape}"

            real_output, fake_output = x0, sample

            real_output = real_output * 0.5 + 0.5
            fake_output = fake_output * 0.5 + 0.5

            mri_output = y0
            mri_output = mri_output * 0.5 + 0.5


            all_real.append(real_output)
            all_fake.append(fake_output)
            all_labels.append(labels)

            whole_real_scan.append(real_output)
            whole_fake_scan.append(fake_output)
            whole_real_scan = torch.cat(whole_real_scan, dim=0).cpu().numpy()
            whole_fake_scan = torch.cat(whole_fake_scan, dim=0).cpu().numpy()

            whole_mri_scan.append(mri_output)
            whole_mri_scan = torch.cat(whole_mri_scan, dim=0).cpu().numpy()


            if args.save_syn_scans:                       
                for batch_idx in range(whole_real_scan.shape[0]):
                    name = str(scan_ids[batch_idx])
                    label = str(LABEL_MAP[int(labels[batch_idx].item())])

                    _whole_fake_scan = whole_fake_scan[batch_idx].squeeze()
                    np.save(os.path.join(sample_dir, f'{name}_{label}_syn_pet.npy'), _whole_fake_scan)


        real_B = torch.cat(all_real, dim=0)
        fake_B = torch.cat(all_fake, dim=0)

        mae_err = F.l1_loss(real_B, fake_B, reduction='none')
        mse_err = F.mse_loss(real_B, fake_B, reduction='none')
        mae = mae_err.flatten(start_dim=1).mean(dim=1)
        mse = mse_err.flatten(start_dim=1).mean(dim=1)
        psnr_all = psnr_per_sample(mse, max_val=1.0)

        df = pd.DataFrame({
            'MAE': mae.cpu().numpy(),
            'MSE': mse.cpu().numpy(),
            'PSNR': psnr_all.cpu().numpy(),
        })
        df.to_csv(os.path.join(sample_dir, '_scores_per_sample.csv'), index=True)

        metrics = {
            "MAE" : (mae.mean(),  mae.std(unbiased=True)),
            "MSE" : (mse.mean(),  mse.std(unbiased=True)),
            "PSNR": (psnr_all.mean(), psnr_all.std(unbiased=True)),
        }

        print('____________________')
        for metric, (mean, std) in metrics.items():
            print(f"{metric}: {mean:.6f} ± {std:.6f}")


        score_file = os.path.join(sample_dir, '_scores.txt')

        with open(score_file, 'a') as f:

            f.write('____________________\n')
            for metric, (mean, std) in metrics.items():
                f.write(f"{metric}: {mean:.6f} ± {std:.6f}\n")

            if args.stratified and len(all_labels) > 0:
                labels_t = torch.cat(all_labels, dim=0).cpu().long()
                unique_labels = sorted(torch.unique(labels_t).tolist())

                mae_cpu = mae.cpu()
                mse_cpu = mse.cpu()
                psnr_cpu = psnr_all.cpu()

                print('____________________')
                print('Stratified by disease group:')
                f.write('____________________\n')
                f.write('Stratified by disease group:\n')

                for lbl in unique_labels:
                    mask = (labels_t == lbl)
                    n = int(mask.sum().item())
                    group_name = LABEL_MAP.get(lbl, str(lbl))

                    def _stat(t):
                        m_ = t.mean().item()
                        s_ = t.std(unbiased=True).item() if n > 1 else 0.0
                        return m_, s_

                    mae_m, mae_s = _stat(mae_cpu[mask])
                    mse_m, mse_s = _stat(mse_cpu[mask])
                    psnr_m, psnr_s = _stat(psnr_cpu[mask])

                    header = f"[{group_name}] (n={n})"
                    l1 = f"  MAE:  {mae_m:.6f} ± {mae_s:.6f}"
                    l2 = f"  MSE:  {mse_m:.6f} ± {mse_s:.6f}"
                    l3 = f"  PSNR: {psnr_m:.6f} ± {psnr_s:.6f}"

                    print(header)
                    print(l1)
                    print(l2)
                    print(l3)
                    f.write(header + '\n')
                    f.write(l1 + '\n')
                    f.write(l2 + '\n')
                    f.write(l3 + '\n')


def psnr_per_sample(mse, max_val=1.0):
    """mse: tensor of shape (B,) containing per‑sample MSE."""
    return 10 * torch.log10((max_val ** 2) / mse)

def create_argparser():
    defaults = dict(
        data_dir="",
        dataset='mri2pet_surface',
        clip_denoised=True,
        num_samples=10000,
        batch_size=16,
        sampler="heun",
        split='train',
        churn_step_ratio=0.,
        rho=7.0,
        steps=40,
        model_path="",
        exp="",
        seed=42,
        ts="",
        upscale=False,
        num_workers=2,
        guidance=1.,
        save_syn_scans=False,
        use_fp16=False,
        test_set='all',
        stratified=False,
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    test()
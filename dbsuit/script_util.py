import argparse

from .karras_diffusion import KarrasDenoiser
from .suit import SUiT_S, SUiT_B, SUiT_L

NUM_CLASSES = 1000


def get_workdir(exp):
    workdir = f'./workdir/{exp}'
    return workdir


def sample_defaults():
    return dict(
        generator="determ",
        clip_denoised=True,
        sampler="euler",
        s_churn=0.0,
        s_tmin=0.002,
        s_tmax=80,
        s_noise=1.0,
        steps=40,
        model_path="",
        seed=42,
        ts="",
    )

def model_and_diffusion_defaults():
    """
    Defaults for image training.
    """
    res = dict(
        dims = 2,
        sigma_data=0.5,
        sigma_min=0.002,
        sigma_max=80.0,
        beta_d=2,
        beta_min=0.1,
        cov_xy=0.,
        image_size=128,
        in_channels=1,
        num_channels=128,
        num_res_blocks=2,
        num_heads=4,
        num_heads_upsample=-1,
        num_head_channels=-1,
        unet_type='suit_B',
        attention_resolutions="32,16,8",
        channel_mult="",
        dropout=0.0,
        class_cond=False,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        resblock_updown=False,
        use_fp16=False,
        use_new_attention_order=False,
        attention_type='flash',
        learn_sigma=False,
        condition_mode=None,
        pred_mode='ve',
        weight_schedule="karras",
        use_fs_feat=False,
        fs_feat_dim=119,
        fs_conditioning_mode='both',
        fs_num_tokens=4,
        surface_cond_channels=0,
        use_topo_loss=False,
        topo_loss_weight=0.1,
    )
    return res


def create_model_and_diffusion(
    dims,
    image_size,
    in_channels,
    class_cond,
    learn_sigma,
    num_channels,
    num_res_blocks,
    channel_mult,
    num_heads,
    num_head_channels,
    num_heads_upsample,
    attention_resolutions,
    dropout,
    use_checkpoint,
    use_scale_shift_norm,
    resblock_updown,
    use_fp16,
    use_new_attention_order,
    attention_type,
    condition_mode,
    pred_mode,
    weight_schedule,
    sigma_data=0.5,
    sigma_min=0.002,
    sigma_max=80.0,
    beta_d=2,
    beta_min=0.1,
    cov_xy=0.,
    unet_type='suit_B',
    use_fs_feat=False,
    fs_feat_dim=119,
    fs_conditioning_mode='both',
    fs_num_tokens=4,
    surface_cond_channels=0,
    use_topo_loss=False,
    topo_loss_weight=0.1,
):
    model = create_model(
        dims,
        image_size,
        in_channels,
        num_channels,
        num_res_blocks,
        unet_type=unet_type,
        channel_mult=channel_mult,
        learn_sigma=learn_sigma,
        class_cond=class_cond,
        use_checkpoint=use_checkpoint,
        attention_resolutions=attention_resolutions,
        num_heads=num_heads,
        num_head_channels=num_head_channels,
        num_heads_upsample=num_heads_upsample,
        use_scale_shift_norm=use_scale_shift_norm,
        dropout=dropout,
        resblock_updown=resblock_updown,
        use_fp16=use_fp16,
        use_new_attention_order=use_new_attention_order,
        attention_type=attention_type,
        condition_mode=condition_mode,
        use_fs_feat=use_fs_feat,
        fs_feat_dim=fs_feat_dim,
        fs_conditioning_mode=fs_conditioning_mode,
        fs_num_tokens=fs_num_tokens,
        surface_cond_channels=surface_cond_channels,
    )
    diffusion = KarrasDenoiser(
        sigma_data=sigma_data,
        sigma_max=sigma_max,
        sigma_min=sigma_min,
        beta_d=beta_d,
        beta_min=beta_min,
        cov_xy=cov_xy,
        image_size=image_size,
        weight_schedule=weight_schedule,
        pred_mode=pred_mode,
        use_topo_loss=use_topo_loss,
        topo_loss_weight=topo_loss_weight,
    )
    return model, diffusion


def create_model(
    dims,
    image_size,
    in_channels,
    num_channels,
    num_res_blocks,
    unet_type="suit_B",
    channel_mult="",
    learn_sigma=False,
    class_cond=False,
    use_checkpoint=False,
    attention_resolutions="16",
    num_heads=1,
    num_head_channels=-1,
    num_heads_upsample=-1,
    use_scale_shift_norm=False,
    dropout=0,
    resblock_updown=False,
    use_fp16=False,
    use_new_attention_order=False,
    attention_type='flash',
    condition_mode=None,
    use_fs_feat=False,
    fs_feat_dim=119,
    fs_conditioning_mode='both',
    fs_num_tokens=4,
    surface_cond_channels=0,
):
    if channel_mult == "":
        if image_size == 512:
            channel_mult = (0.5, 1, 1, 2, 2, 4, 4)
        elif image_size == 256:
            channel_mult = (1, 1, 2, 2, 4, 4)
        elif image_size == 128:
            channel_mult = (1, 1, 2, 3, 4)
        elif image_size == 112:
            channel_mult = (1, 2, 3, 4)
        elif image_size == 96:
            channel_mult = (1, 2, 3, 4)
        elif image_size == 64:
            channel_mult = (1, 2, 3, 4)
        elif image_size == 32:
            channel_mult = (1, 2, 3, 4)
        else:
            channel_mult = (1, 2, 3, 4)
            # raise ValueError(f"unsupported image size: {image_size}")
    else:
        channel_mult = tuple(int(ch_mult) for ch_mult in channel_mult.split(","))
   
    attention_ds = []
    for res in attention_resolutions.split(","):
        # attention_ds.append(image_size // int(res))
        attention_ds.append(int(res))
    
    print(f"======net_type: {unet_type}=========")
    if unet_type == 'suit_B':
        return SUiT_B(
            ico_order_in = 5,
            condition_mode = condition_mode,
            channels = in_channels,
            use_fs_feat = use_fs_feat,
            fs_feat_dim = fs_feat_dim,
            fs_conditioning_mode = fs_conditioning_mode,
            fs_num_tokens = fs_num_tokens,
            surface_cond_channels = surface_cond_channels,
        )
    elif unet_type == 'suit_S':
        return SUiT_S(
            ico_order_in = 5,
            condition_mode = condition_mode,
            channels = in_channels,
            use_fs_feat = use_fs_feat,
            fs_feat_dim = fs_feat_dim,
            fs_conditioning_mode = fs_conditioning_mode,
            fs_num_tokens = fs_num_tokens,
            surface_cond_channels = surface_cond_channels,
        )
    elif unet_type == 'suit_L':
        return SUiT_L(
            ico_order_in = 5,
            condition_mode = condition_mode,
            channels = in_channels,
            use_fs_feat = use_fs_feat,
            fs_feat_dim = fs_feat_dim,
            fs_conditioning_mode = fs_conditioning_mode,
            fs_num_tokens = fs_num_tokens,
            surface_cond_channels = surface_cond_channels,
        )

    else:
        raise ValueError(f"Unsupported unet type: {unet_type}")



def add_dict_to_argparser(parser, default_dict):
    for k, v in default_dict.items():
        v_type = type(v)
        if v is None:
            v_type = str
        elif isinstance(v, bool):
            v_type = str2bool
        parser.add_argument(f"--{k}", default=v, type=v_type)


def args_to_dict(args, keys):
    return {k: getattr(args, k) for k in keys}


def str2bool(v):
    """
    https://stackoverflow.com/questions/15008758/parsing-boolean-values-with-argparse
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("boolean value expected")

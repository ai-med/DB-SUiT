import torch


import numpy as np
# import imageio

import torch.distributed as dist

from torch.utils.data.sampler import Sampler

from torch.utils.data import DataLoader

from .mri2pet_surface import Mri2petSurfaceDataset












class InfiniteBatchSampler(Sampler):
    def __init__(self, dataset_len, batch_size, seed=0, filling=False, shuffle=True, drop_last=False):
        self.dataset_len = dataset_len
        self.batch_size = batch_size
        self.iters_per_ep = dataset_len // batch_size if drop_last else (dataset_len + batch_size - 1) // batch_size
        self.max_p = self.iters_per_ep * batch_size
        self.filling = filling
        self.shuffle = shuffle
        self.epoch = 0
        self.seed = seed
        self.indices = self.gener_indices()
    
    def gener_indices(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch + self.seed)
            indices = torch.randperm(self.dataset_len, generator=g).numpy()
        else:
            indices = torch.arange(self.dataset_len).numpy()
        
        tails = self.batch_size - (self.dataset_len % self.batch_size)
        if tails != self.batch_size and self.filling:
            tails = indices[:tails]
            np.random.shuffle(indices)
            indices = np.concatenate((indices, tails))
        
        # built-in list/tuple is faster than np.ndarray (when collating the data via a for-loop)
        # noinspection PyTypeChecker
        return tuple(indices.tolist())
    
    def __iter__(self):
        self.epoch = 0
        while True:
            self.epoch += 1
            p, q = 0, 0
            while p < self.max_p:
                q = p + self.batch_size
                yield self.indices[p:q]
                p = q
            if self.shuffle:
                self.indices = self.gener_indices()
    
    def __len__(self):
        return self.iters_per_ep


class DistInfiniteBatchSampler(InfiniteBatchSampler):
    def __init__(self, world_size, rank, dataset_len, glb_batch_size, seed=0, repeated_aug=0, filling=False, shuffle=True):
        # from torchvision.models import ResNet50_Weights
        # RA sampler: https://github.com/pytorch/vision/blob/5521e9d01ee7033b9ee9d421c1ef6fb211ed3782/references/classification/sampler.py
        
        assert glb_batch_size % world_size == 0
        self.world_size, self.rank = world_size, rank
        self.dataset_len = dataset_len
        self.glb_batch_size = glb_batch_size
        self.batch_size = glb_batch_size // world_size
        
        self.iters_per_ep = (dataset_len + glb_batch_size - 1) // glb_batch_size
        self.filling = filling
        self.shuffle = shuffle
        self.repeated_aug = repeated_aug
        self.epoch = 0
        self.seed = seed
        self.indices = self.gener_indices()
    
    def gener_indices(self):
        global_max_p = self.iters_per_ep * self.glb_batch_size  # global_max_p % world_size must be 0 cuz glb_batch_size % world_size == 0
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch + self.seed)
            global_indices = torch.randperm(self.dataset_len, generator=g)
            if self.repeated_aug > 1:
                global_indices = global_indices[:(self.dataset_len + self.repeated_aug - 1) // self.repeated_aug].repeat_interleave(self.repeated_aug, dim=0)[:global_max_p]
        else:
            global_indices = torch.arange(self.dataset_len)
        filling = global_max_p - global_indices.shape[0]
        if filling > 0 and self.filling:
            global_indices = torch.cat((global_indices, global_indices[:filling]))
        global_indices = tuple(global_indices.numpy().tolist())
        
        seps = torch.linspace(0, len(global_indices), self.world_size + 1, dtype=torch.int)
        local_indices = global_indices[seps[self.rank]:seps[self.rank + 1]]
        self.max_p = len(local_indices)
        return local_indices






def load_data(
    dims,
    data_dir,
    dataset,
    batch_size,
    image_size,
    deterministic=False,
    include_test=False,
    test_only=False,
    test_set='all',
    seed=42,
    num_workers=2,
):
  # Compute batch size for this worker.
  
    if not test_only:
        if dataset == 'mri2pet_surface':
            trainset = Mri2petSurfaceDataset(stage='train')
            valset = Mri2petSurfaceDataset(stage='val')
            if include_test:
                testset = Mri2petSurfaceDataset(stage='test')
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")

        loader = DataLoader(
            dataset=trainset, num_workers=num_workers, pin_memory=True,
            batch_sampler=DistInfiniteBatchSampler(
                dataset_len=len(trainset), glb_batch_size=batch_size*dist.get_world_size(), seed=seed,
                shuffle=not deterministic, filling=True, rank=dist.get_rank(), world_size=dist.get_world_size(),
            )
        )
        
        
        num_tasks = dist.get_world_size()
        global_rank = dist.get_rank()
        sampler = torch.utils.data.DistributedSampler(
                valset, num_replicas=num_tasks, rank=global_rank, shuffle=False, drop_last=False
            )
        val_loader = torch.utils.data.DataLoader(
            valset, batch_size=batch_size,
            sampler=sampler, num_workers=num_workers,  drop_last=False)
        
        if include_test:
            
            num_tasks = dist.get_world_size()
            global_rank = dist.get_rank()
            sampler = torch.utils.data.DistributedSampler(
                    testset, num_replicas=num_tasks, rank=global_rank, shuffle=False, drop_last=False
                )
            test_loader = torch.utils.data.DataLoader(
            testset, batch_size=batch_size,
            sampler=sampler, num_workers=num_workers,  shuffle=False,drop_last=False)
            
            return loader, val_loader, test_loader
        else:
            return loader, val_loader
    
    else:
        if dataset == 'mri2pet_surface':
            testset = Mri2petSurfaceDataset(stage='test')
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")

        num_tasks = dist.get_world_size()
        global_rank = dist.get_rank()
        sampler = torch.utils.data.DistributedSampler(
                testset, num_replicas=num_tasks, rank=global_rank, shuffle=False, drop_last=False
            )
        test_loader = torch.utils.data.DataLoader(
            testset, batch_size=batch_size,
            sampler=sampler, num_workers=num_workers,  shuffle=False,drop_last=False)
        
        return test_loader


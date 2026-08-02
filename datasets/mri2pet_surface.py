import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import logging


LOG = logging.getLogger(__name__)

# change according to the dataset used
DIAGNOSIS_MAP = {"CN": 0, "Dementia": 1, "MCI": 2}

def process_and_min_max_normalize(df, mode='mri'):
    data = np.stack(df.to_numpy())
    
    if mode == 'mri':
        global_min = 0.0
        global_max = 5.0
    elif mode == 'pet':
        global_min = 0.0
        global_max = 3.0 # change according to the dataset used

        data = np.clip(data, global_min, global_max)
    
    elif mode == 'area':
        global_min = 0.0
        global_max = 1.5 # change according to the dataset used
    elif mode == 'curv':
        # normalize per sample to [0, 1]
        data_min = data.min(axis=1, keepdims=True)
        data_max = data.max(axis=1, keepdims=True)
        data = (data - data_min) / (data_max - data_min + 1e-8)
        return data
    elif mode == 'sulc':
        # normalize per sample to [0, 1]
        data_min = data.min(axis=1, keepdims=True)
        data_max = data.max(axis=1, keepdims=True)
        data = (data - data_min) / (data_max - data_min + 1e-8)
        return data
    else:
        raise ValueError(f"Mode {mode} not recognized. ")
    
    data = (data - global_min) / (global_max - global_min + 1e-8)
    
    return data

class Mri2petSurfaceDataset(Dataset):
    def __init__(
        self,
        data_path = ['data/path/ico5_'],
        stage = 'train',
        fs_mode = 'volumes',  # 'all': age+sex+all FS features, 'volumes': age+sex+volume subset, 'demographics': age+sex only
    ):
        super().__init__()

        self.data_path = data_path
        self.stage = stage
        self.fs_mode = fs_mode

        if stage == 'train':
            if isinstance(data_path, list):
                self.data_path = [dp + 'train.feather' for dp in data_path]
            else:
                self.data_path = data_path + 'train.feather'
        elif stage == 'val':
            if isinstance(data_path, list):
                self.data_path = [dp + 'val.feather' for dp in data_path]
            else:
                self.data_path = data_path + 'val.feather'
        elif stage == 'test':
            if isinstance(data_path, list):
                self.data_path = [dp + 'test.feather' for dp in data_path]
            else:
                self.data_path = data_path + 'test.feather'
        

        self._load()
    

    def _load(self):
        if isinstance(self.data_path, list):
            dfs = [pd.read_feather(dp) for dp in self.data_path]
            df_loaded = pd.concat(dfs, ignore_index=True)
        else:
            df_loaded = pd.read_feather(self.data_path)
        
        self.pet_data = torch.tensor(process_and_min_max_normalize(df_loaded['pet_data'], mode='pet'), dtype=torch.float32)
        self.mri_data = torch.tensor(process_and_min_max_normalize(df_loaded['mri_data'], mode='mri'), dtype=torch.float32)
        self.len_data = self.mri_data.shape[0]

        self.area_data = torch.tensor(process_and_min_max_normalize(df_loaded['area_data'], mode='area'), dtype=torch.float32)
        self.curv_data = torch.tensor(process_and_min_max_normalize(df_loaded['curv_data'], mode='curv'), dtype=torch.float32)
        self.sulc_data = torch.tensor(process_and_min_max_normalize(df_loaded['sulc_data'], mode='sulc'), dtype=torch.float32)
        
        
        assert self.pet_data.shape == self.mri_data.shape, "PET and MRI data shape mismatch"
        
        self.data_ids = df_loaded['ID'].to_list()

        self.data_dx = df_loaded['dx'].to_list()

        LOG.info("DATASET: %s", self.data_path)
        LOG.info("SAMPLES: %d", self.len_data)

        LOG.info("Input Shape: {}".format(self.mri_data.shape))

        print("DATASET: ", self.data_path)
        print("SAMPLES: ", self.len_data)
        print("Input Shape: {}".format(self.mri_data.shape))

        labels, counts = np.unique(self.data_dx, return_counts=True)
        LOG.info("Classes: %s", pd.Series(counts, index=labels))
        print("Classes: ", pd.Series(counts, index=labels))   

        self._diagnosis = [DIAGNOSIS_MAP[d] for d in self.data_dx]

        # Load age and sex
        self.data_age = df_loaded['age'].to_list()
        self.data_sex = df_loaded['sex'].to_list()

        # Load FS features based on fs_mode
        if self.fs_mode == 'all':
            self.data_fs_feats = df_loaded['fs_data'].to_list()
        elif self.fs_mode == 'volumes':
            self.data_fs_feats = df_loaded['fs_data_volumes'].to_list()
        elif self.fs_mode == 'demographics':
            self.data_fs_feats = None
        else:
            raise ValueError(f"fs_mode must be 'all', 'volumes', or 'demographics', got '{self.fs_mode}'")

        # Compute total tabular dim: age(1) + sex(1) + fs_features
        fs_dim = len(self.data_fs_feats[0]) if self.data_fs_feats is not None else 0
        self.tabular_dim = 2 + fs_dim
        print(f"Tabular data: fs_mode='{self.fs_mode}', dim={self.tabular_dim} (age+sex+{fs_dim} FS features)")
    
    def __len__(self):
        return self.len_data

    def __getitem__(self, idx):

        mri_scan = self.mri_data[idx].unsqueeze(0)
        pet_scan = self.pet_data[idx].unsqueeze(0)
        data_id = self.data_ids[idx]

        area_data = self.area_data[idx].unsqueeze(0)
        curv_data = self.curv_data[idx].unsqueeze(0)
        sulc_data = self.sulc_data[idx].unsqueeze(0)

        dx = self._diagnosis[idx]

        # Build tabular vector: [age, sex, fs_features...]
        age = self.data_age[idx]
        sex = self.data_sex[idx]
        parts = [np.array([age, sex], dtype=np.float32)]
        if self.data_fs_feats is not None:
            parts.append(np.asarray(self.data_fs_feats[idx], dtype=np.float32))
        fs_feats = torch.from_numpy(np.concatenate(parts))

        return pet_scan, mri_scan, area_data, curv_data, sulc_data, dx, fs_feats, data_id
import numpy as np
import torch
import torch.utils.data as data
import pandas as pd
import os
import utils.tools as tools


def _resolve_label(path, label):
    if isinstance(label, str) and label.strip() and label.lower() != "nan":
        return label.strip()

    normalized_path = str(path).replace("\\", "/")
    parent_name = os.path.basename(os.path.dirname(normalized_path))
    if parent_name:
        return parent_name

    return str(label)


class UCFDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, label_map: dict, normal: bool = False):
        self.df = pd.read_csv(file_path)
        self.df = self.df.loc[self.df["path"].apply(os.path.exists)].reset_index(drop=True)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.label_map = label_map
        self.normal = normal
        if normal == True and test_mode == False:
            self.df = self.df.loc[self.df["label"] == "Normal"]
            self.df = self.df.reset_index()
        elif test_mode == False:
            self.df = self.df.loc[self.df["label"] != "Normal"]
            self.df = self.df.reset_index()

    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        path = self.df.loc[index]["path"]
        label = _resolve_label(path, self.df.loc[index]["label"])
        clip_feature = np.load(self.df.loc[index]["path"])
        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        clip_label = self.df.loc[index]["label"]
        if self.test_mode == False:
            return clip_feature, clip_label, clip_length
        else:
            return clip_feature, clip_label, clip_length, path, label


class XDDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, label_map: dict):
        self.df = pd.read_csv(file_path)
        self.df = self.df.loc[self.df["path"].apply(os.path.exists)].reset_index(drop=True)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.label_map = label_map

    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        path = self.df.loc[index]["path"]
        label = _resolve_label(path, self.df.loc[index]["label"])
        clip_feature = np.load(self.df.loc[index]["path"])
        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        clip_label = self.df.loc[index]["label"]
        if self.test_mode == False:
            return clip_feature, clip_label, clip_length
        else:
            return clip_feature, clip_label, clip_length, path, label


class MVS1Dataset(XDDataset):
    pass

import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import albumentations as A
import PIL
import timm
from pprint import pprint
from tqdm import tqdm
from torch.nn.modules.dropout import Dropout
import torchmetrics

from torch.utils.data import random_split

import matplotlib.pyplot as plt

class DishDataset(Dataset):
  def __init__(self, df, config, is_train=True):
    self.df = df.reset_index(drop=True)
    self.transforms = get_transforms(config=config, is_train=is_train)
    self.is_train = is_train
    self.config = config
    self.num_ingr_classes = config.NUM_INGRIDIENT_CLASSES

    # Приводим столбец ингридиентов в датафрейме к нужному виду
    self.df['ingredients'] = self.df['ingredients'].str.replace('ingr_', '').str.replace(r'(^|;)0+(?=\d)', r'\1', regex=True).str.split(';')

  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    img_path = self.config.IMG_DIR / self.df.loc[idx, 'dish_id'] / 'rgb.png'
    image = PIL.Image.open(img_path)
    transformed_image = self.transforms(image=np.array(image))

    total_mass = self.df['total_mass'][idx]

    ingridients = self.df['ingredients'][idx]
    ingrid_tensor_mhot = multi_hot_encoder(ingridients, self.config.NUM_INGRIDIENT_CLASSES)  

    return {
        'image' : transformed_image['image'],
        'dish_id' : self.df.loc[idx, 'dish_id'],
        'target' : torch.tensor(self.df.loc[idx, 'total_calories'], dtype=torch.float32),
        'ingredients' : ingrid_tensor_mhot.float(),
        'total_mass' : total_mass.astype(float)
    }

def multi_hot_encoder(input_list, num_classes=4):
  #batch_size = len(input_list)
  multi_hot = torch.zeros(num_classes)
  for cls in input_list:
    multi_hot[int(cls)] = 1
  return multi_hot

def get_transforms(config, is_train = True):
  im_cfg = timm.get_pretrained_cfg(config.IMG_MODEL_NAME)
  if is_train:
    transforms = A.Compose([
        A.SmallestMaxSize(max_size=max(im_cfg.input_size[1], im_cfg.input_size[2]), p=1),
        A.RandomCrop(height=im_cfg.input_size[1], width=im_cfg.input_size[2], p=1),
        A.Affine(scale=(0.8, 1.2),
                 rotate=(-15, 15),
                 translate_percent=(-0.1, 0.1),
                 shear = (-10, 10),
                 p=0.8),
        A.CoarseDropout(num_holes_range=(2, 8),
                        hole_height_range=(im_cfg.input_size[1] * 0.05, im_cfg.input_size[1] * 0.15),
                        hole_width_range=(im_cfg.input_size[2] * 0.05, im_cfg.input_size[2] * 0.15),
                        fill=0,
                        p=0.5),
        A.ColorJitter(brightness=0.2,
                      contrast=0.2,
                      saturation=0.2,
                      hue=0.01,
                      p=0.7),
        A.Normalize(mean=im_cfg.mean, std=im_cfg.std),
        A.ToTensorV2()
    ])
  else:
    transforms = A.Compose([
        A.SmallestMaxSize(max_size=max(im_cfg.input_size[1], im_cfg.input_size[2]), p=1),
        A.CenterCrop(height=im_cfg.input_size[1], width=im_cfg.input_size[2], p=1),
        A.Normalize(mean=im_cfg.mean, std=im_cfg.std),
        A.ToTensorV2()
    ])
  return transforms
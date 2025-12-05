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
from dataset import DishDataset, get_transforms
import torch.nn.init as init

def seed_everything(seed: int):
  #random.seed(seed)
  #os.environ["PYTHONHASHSEED"] = str(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)
  torch.backends.cudnn.benchmark = True

def set_requires_grad(model, unfreeze_blocks):
  patterns = unfreeze_blocks.split('|')
  for w in model.named_parameters():
    if any([w[0].startswith(p) for p in patterns]):
      w[1].requires_grad = True
    else:
      w[1].requires_grad = False

# Инициализация ксавьера
def init_xavier(m):
    if isinstance(m, nn.Linear):
        init.xavier_uniform_(m.weight)
        if m.bias is not None:
            init.zeros_(m.bias)

# Инициализация  HE
def init_he(m):
    if isinstance(m, nn.Linear):
        init.kaiming_uniform_(
            m.weight,
            nonlinearity='relu'
        )
        if m.bias is not None:
            init.zeros_(m.bias)

def init_normal(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight)
        if m.bias is not None:
            init.zeros_(m.bias)

class DishModel(nn.Module):
  def __init__(self, config, norm_params):
    super().__init__()
    self.config = config
    self.im_model = timm.create_model(config.IMG_MODEL_NAME, pretrained=True, num_classes=0)
    set_requires_grad(self.im_model, self.config.IMAGE_MODEL_UNFREEZE)

    self.norm_params = norm_params

    regressor_input_size = self.im_model.num_features + self.config.NUM_INGRIDIENT_CLASSES + 1
    self.regressor = nn.Sequential(
        nn.Linear(regressor_input_size, config.HIDDEN_LAYERS),
        nn.LayerNorm(config.HIDDEN_LAYERS),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(config.HIDDEN_LAYERS, 1)
        #nn.Linear(self.config.NUM_INGRIDIENT_CLASSES + 1, 1)
    )

    self.regressor.apply(init_he)

  def forward(self, x_image, x_ingr, x_total_mass):
    # Нормализация
    x_total_mass_norm = (x_total_mass - self.norm_params['mean_mass']) / self.norm_params['std_mass']


    im_model_out = self.im_model(x_image)
    regressor_input = torch.cat([im_model_out, x_ingr, x_total_mass_norm.unsqueeze(1)], dim=1).float() # Объединили 3 входа
    #regressor_out = self.regressor(regressor_input)
    #regressor_input = torch.cat([x_ingr, x_total_mass_norm.unsqueeze(1)], dim=1).float() 
    regressor_out = self.regressor(regressor_input)
    regressor_out_denorm = regressor_out * self.norm_params['std_target'] + self.norm_params['mean_target']
    return regressor_out_denorm

def validate(model, val_dl, device, metric):
  model.eval()
  with torch.no_grad():
    for batch in val_dl:
      batch_x = {
        'x_image': batch['image'].to(device),
        'x_ingr': batch['ingredients'].to(device),
        'x_total_mass': batch['total_mass'].to(device)
      }
      batch_y = batch['target'].to(device).unsqueeze(1)
      

      out = model(**batch_x)

      _ = metric(out, batch_y)
    metric_val = metric.compute().cpu().numpy()
  return metric_val

def train(config, device):
  df = pd.read_csv(config.DISH_PATH).loc[:config.DF_SIZE_LIMIT, :]
  train_df = df[df['split'] == 'train']
  val_df = df[df['split'] == 'test']

  # Считаем mean и std для нормализации
  norm_params = {
    'mean_mass': train_df['total_mass'].mean(),
    'std_mass': train_df['total_mass'].std(),
    'mean_target': train_df['total_calories'].mean(),
    'std_target': train_df['total_calories'].std()
  }


  # Определяем датасеты
  train_ds = DishDataset(df=train_df, config=config, is_train=True)
  val_ds = DishDataset(df=val_df, config=config, is_train=False)

  # Определяем даталоадеры
  train_dl = DataLoader(train_ds,
                        batch_size=config.BATCH_SIZE,
                        shuffle=True,
                        num_workers=2,
                        pin_memory=True,
                        persistent_workers=True)
  val_dl = DataLoader(val_ds,
                      batch_size=config.BATCH_SIZE,
                      shuffle=False,
                      num_workers=2,
                      pin_memory=True,
                      persistent_workers=True)

  # Определяем модель
  model = DishModel(config=config, norm_params=norm_params).to(device)

  # Определяем оптимизатор
  # optimizer = torch.optim.SGD(
  #   model.parameters(),
  #   lr=0.0001,
  #   momentum=0.2,
  #   weight_decay=1e-5,
  #   nesterov=True)

  optimizer = torch.optim.AdamW(
      [
          {
              'params' : model.regressor.parameters(),
              'lr' : config.REGRESSOR_LR
          },
          {
              'params' : model.im_model.parameters(),
              'lr' : config.IMAGE_LR
          }
      ])

  criterion = nn.MSELoss()

  MAE_metric_train = torchmetrics.MeanAbsoluteError().to(device)
  MAE_metric_val = torchmetrics.MeanAbsoluteError().to(device)
  best_model_MAE = float('inf')


  # Для дебагинга выводим параметры модели и их статусы обучения
  for name, param in model.named_parameters():
    print(
        f"{name:40} "
        f"requires_grad={param.requires_grad} "
        f"shape={tuple(param.shape)}"
    )

  for epoch in range(config.EPOCHS):

    model.train()
    train_loss = 0
    for batch in tqdm(train_dl, desc=f'Epoch {epoch}'):
      batch_x = {
        'x_image': batch['image'].to(device),
        'x_ingr': batch['ingredients'].to(device),
        'x_total_mass': batch['total_mass'].to(device)
      }
        
      batch_y = batch['target'].unsqueeze(1).to(device)
      optimizer.zero_grad()
      out = model(**batch_x)

      loss = criterion(out, batch_y)
      loss.backward()
      optimizer.step()

      train_loss += loss.item()
      _ = MAE_metric_train(out, batch_y)


    MAE_train = MAE_metric_train.compute().cpu().numpy()
    MAE_val = validate(model, val_dl, device, MAE_metric_val)

    if MAE_val < best_model_MAE:
      best_model_MAE = MAE_metric_val
      torch.save(model.state_dict(), config.MODELS_DIR / 'best_model.pth')

    print(f'Train MAE: {MAE_train}, Val MAE: {MAE_val}')
from tqdm import tqdm

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from torchvision.utils import save_image
from torchvision import transforms
import torchvision.utils as vutils

import os
import matplotlib.pyplot as plt
import numpy as np

from util import *
from model import SwinIRTransformer
from datasets import DIV2K
curDir = './'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

checkpoint_dir = './checkpoints-Transform'
os.makedirs(checkpoint_dir, exist_ok=True)

sample_dir = './samples-Transform'
os.makedirs(sample_dir, exist_ok=True) 

num_epochs = 100
batch_size = 16
learning_rate = 1e-4

DIV2K_root = './data/DIV2K'


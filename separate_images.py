from sklearn.neighbors import NearestNeighbors
from typing import Dict
import numpy as np
import pickle
from PIL import Image
import tkinter as tk
from tkinter import filedialog
import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd

from sklearn.preprocessing import normalize
import test2_all_func as test2


application_window = tk.Tk()
application_window.attributes("-topmost", True)
application_window.withdraw()
filepath = filedialog.askdirectory()
#here we are choosing the image
exc = '1760.jpg'
# Directory of your dataset images
img_dir = filepath

with open("cnn_embeddings.pkl", "rb") as f:
    all_embeddings = pickle.load(f)
        
vgg_embeddings,resnet_embeddings,inception_embeddings,densenet_embeddings,dataset_image_names=test2.get_separate_image_emb(all_embeddings)

test2.sep_model('VGG', vgg_embeddings, dataset_image_names, exc, img_dir)
test2.sep_model('ResNet', resnet_embeddings, dataset_image_names, exc, img_dir)
test2.sep_model('Inception', inception_embeddings, dataset_image_names, exc, img_dir)
test2.sep_model('DenseNet', densenet_embeddings, dataset_image_names, exc, img_dir)


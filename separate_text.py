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

with open('final_var_text_embeddings.pkl', 'rb') as file:
    text_embeddings = pickle.load(file)

simplernn = text_embeddings['simpleRnn']
gru = text_embeddings['gru']
lstm = text_embeddings['lstm']
dataset_image_names = list(simplernn.keys())
test2.sep_model('VGG', simplernn, dataset_image_names, exc, img_dir)
test2.sep_model('ResNet', gru, dataset_image_names, exc, img_dir)
test2.sep_model('Inception', lstm, dataset_image_names, exc, img_dir)


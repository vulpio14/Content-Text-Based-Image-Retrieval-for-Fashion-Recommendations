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

comb_img,common_names=test2.get_data_img_embeddings('combined')
#comb_ext=test2.get_data_text_embeddings()

#combined_embeddings_dataset=np.concatenate((comb_img, comb_ext), axis=1)

comb_ext,img_path=test2.generate_emb_ext('combined')

comb_norm_dat,comb_norm_ext=test2.normalize_all(comb_img,comb_ext)
print("Start")
fin_list={}
for i in range(5,6):
    temp_name=f"{i}.jpg"
    fin_list['temp_name']=test2.get_reccomendation(comb_norm_dat,comb_norm_ext,common_names,img_path)

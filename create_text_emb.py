# script to read all json files and create text embeddings
import pandas as pd
import numpy as np
import os
import glob
import json
import pickle
from matplotlib import pyplot as plt
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')
nltk.download('omw-1.4')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import text_embeddings as KK
import torch.nn as nn

import tkinter as tk
from tkinter import filedialog
import os
application_window=tk.Tk()
application_window.attributes("-topmost",True)
application_window.withdraw()

filepath=filedialog.askdirectory()

#folder_path=r'C:\Users\Kamilla\Documents\Final Project\fashion-dataset\styles'
search_pattern=os.path.join(filepath, '*.json')

json_files=glob.glob(search_pattern)

all_json_data=[]

for json_file in json_files:
    try:
        with open(json_file, 'r', encoding='utf-8') as file:
            data=json.load(file)
            print(f"Reading file {json_file}")
            all_json_data.append(data)
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON from file {json_file}: {e}")
    except Exception as e:
        print(f"An error occurred while reading {json_file}: {e}")

pickle_filename = 'all_json_data.pkl'
with open(pickle_filename, 'wb') as file:
    pickle.dump(all_json_data, file)

pickle_filename='all_json_data.pkl'

with open(pickle_filename, 'rb') as file:
    all_json_data=pickle.load(file)
KK.extract_data_func(all_json_data)
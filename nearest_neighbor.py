from sklearn.neighbors import NearestNeighbors
from typing import Dict
import numpy as np
import pickle
from PIL import Image
from matplotlib import pyplot as plt

# Function to extract the embeddings needed for fitting and other purposes
def extract_embeddings(combo_embeddings: Dict[str, Dict[str, np.ndarray]], exclude: str = None):
    """

    Args:
        combo_embeddings (Dict[str, Dict[str, np.ndarray]]): the nested dictionary with embeddings and model combination labels
        exclude (str): image name that you want to exclude, could used for testing
    
    Result:
        Dict[str, np.ndarray]
        str: name of model combination
        2D numpy array: list of the embedding for each image
        
        Optional: embeddings of the excluded image as Dict[str, np.ndarray]
    """
    d = {}
    d_exclude = {}
    #names={}
    for key, value in combo_embeddings.items():
        l = []
        nlist=[]
        for k, v in value.items():
            if exclude != None:
                if k != exclude:
                    l.append(v)
                else:
                    d_exclude[key] = v
                    
            else:
                np.append(l, v)
                #nlist.append(k)
        d[key] = np.array(l)
        #names[key]=nlist
    
    if exclude == None:
        return d,names
    else:
        return d, d_exclude
    

# Function to get the recommended images from the index
#i am going to slightly change this function
#def index_to_image(combo_embeddings: Dict[str, Dict[str, np.ndarray]], indices: list):
def index_to_image(combo_embeddings, indices, model_type, exclude=None):
    """

    Args:
        combo_embeddings (Dict[str, Dict[str, np.ndarray]]): the nested dictionary with embeddings and model combination labels
        indices: indices of the images
    
    Result:
        List of the images indices refer to
    """
    '''
    l = []
    for key, value in combo_embeddings.items():
        count = 0
        for k, v in value.items():
            if count in indices[0]:
                l.append(k)
            count += 1
            if len(l) == len(indices[0]):
                return l
    '''
    #img_names=list(combo_embeddings[model_type].keys())
    img_names=list(combo_embeddings[model_type].keys())
    if exclude is not None:
        img_names.remove(exclude)
    recommended=[img_names[i] for i in indices[0]]
    return recommended

def display_images(inp_img_name,reccomendation,img_dir,model):
    '''function to display an image
    Subject to change
    (str,list,str) -> none
    
    '''
    nums=len(reccomendation)
    #plt.figure(figsize=(15,10))
    plt.figure(figsize=(15,5))

    plt.subplot(1,nums+1,1)
    inp_path=os.path.join(img_dir,inp_img_name)
    inp_img=Image.open(inp_path)
    plt.imshow(inp_img)
    plt.title(f"Inputted image {inp_img_name}\n model type {str(model)}")
    plt.axis('off')

    for i, name in enumerate(reccomendation):
        plt.subplot(1,nums+1,i+2)
        temp_path=os.path.join(img_dir,name)
        img=Image.open(temp_path)
        plt.imshow(img)
        plt.title(f"Reccomendation {i+1}")
        plt.savefig(f"{str(i)+name}")
        
    plt.show()
        

import tkinter as tk
from tkinter import filedialog
import os
application_window=tk.Tk()
application_window.attributes("-topmost",True)
application_window.withdraw()

filepath=filedialog.askdirectory()

#img_path=Path(filepath+"/Images_2")
# Take one of the images out of the embedding and then use the others for fitting
with open('combo_embeddings.pkl', 'rb') as file:
    combo_embeddings = pickle.load(file)
    
# print(combo_embeddings[('vgg', 'lstm')].keys())
exc='14299.jpg'
fit_embeddings, train_embeddings = extract_embeddings(combo_embeddings, exc)
#img_dir=r"C:\Users\Kamilla\Documents\Final Project\fashion-dataset\images"
img_dir=filepath
# Loop through each model combination and take a look at average distance from top 5 neighbors
for fit_combo, fit_embedding in fit_embeddings.items():
    print('Model Combo: ', fit_combo)
    for train_combo, train_embedding in train_embeddings.items():
        if fit_combo == train_combo:
            nn = NearestNeighbors(n_neighbors=5, metric='cosine') 
            nn.fit(fit_embedding)

            # Find the top 5 nearest neighbors
            distances, indices=nn.kneighbors([train_embedding])
            rec=index_to_image(combo_embeddings, indices, fit_combo, exclude=exc)
            print("Image name of the top 5 nearest neighbors:", rec)
            print("Distances to the top 5 nearest neighbors:", distances)
            print("Average Distance: ", np.mean(distances))
            display_images(exc,rec,img_dir,fit_combo)

# TODO: Visualize to see actual top 5 recommendations


##### TEST 2: USING IMAGE NOT IN DATASET #####






##### TEST 2: USING IMAGE NOT IN DATASET #####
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
from tkinter import filedialog
from matplotlib import pyplot as plt
# Define the image transformations
transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

###### VGGNet ######

def extract_vgg_embeddings(image_path):
    vgg16 = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
    vgg16.eval()
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0) 
    with torch.no_grad():
        embedding = vgg16.features(image_tensor).view(-1).numpy() 
    return embedding
                
###### ResNet ######

def extract_resnet_embeddings(image_path):
    resnet50 = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet50.eval()
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0) 
    with torch.no_grad():
        embedding = resnet50(image_tensor).squeeze().numpy() 
    return embedding

###### Inception ######

def extract_inception_embeddings(image_path):
    inceptionv3 = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT, aux_logits=True)
    inceptionv3.eval()
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)  
    with torch.no_grad():
        embedding = inceptionv3(image_tensor).squeeze().numpy() 
    return embedding


###### DenseNet ######

def extract_densenet_embeddings(image_path):
    densenet121 = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    densenet121.eval()
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0) 
    with torch.no_grad():
        embedding = densenet121.features(image_tensor).view(-1).numpy() 
    return embedding

def get_separate_image_emb(embs):

        vgg_temp=embs['vgg']
        resnet_temp=embs['resnet']
        inception_temp=embs['inception']
        densenet_temp=embs['densenet']
        #get the names for now so that we can get them by their name
        dataset_image_names = list(vgg_temp.keys())

        vgg_emb=np.array([vgg_temp[img_name] for img_name in dataset_image_names])
        resnet_emb=np.array([resnet_temp[img_name] for img_name in dataset_image_names])
        inception_emb=np.array([inception_temp[img_name] for img_name in dataset_image_names])
        densenet_emb=np.array([densenet_temp[img_name] for img_name in dataset_image_names])

        #making sure that the images are having the correct image/text embeddings
        #otherwise nothing works
        
        return vgg_emb,resnet_emb,inception_emb,densenet_emb,dataset_image_names



    


def get_data_img_embeddings(which_kind):
    '''Creates a variable that contains all combined image embeddings for our images from the dataset
        Args: None
        Returns: np.array,list
    '''
    if which_kind=='combined' or which_kind=='image':
    #open the saved embeddings
        with open("cnn_embeddings.pkl", "rb") as f:
            all_embeddings = pickle.load(f)
        
        

        
        vgg_emb, resnet_emb, inception_emb, densenet_emb,dataset_image_names=get_separate_image_emb(all_embeddings)
        common_image_names = list(set(dataset_image_names))
        combined_image_emb_fin=np.concatenate((vgg_emb, resnet_emb, inception_emb, densenet_emb), axis=1)
        combined_image_embeddings = combined_image_emb_fin[[dataset_image_names.index(img) for img in common_image_names]]

    if which_kind=='combined' or which_kind=='text':

        with open('final_var_text_embeddings.pkl', 'rb') as file:
            text_embeddings = pickle.load(file)

        simplernn=text_embeddings['simpleRnn']
        gru=text_embeddings['gru']
        lstm=text_embeddings['lstm']

        #dataset_image_names=list(simplernn.keys())
        simple_rnn_embeddings=np.array([simplernn[img_name] for img_name in common_image_names])
        text_gru_embeddings=np.array([gru[img_name] for img_name in common_image_names])
        lstm_embeddings=np.array([lstm[img_name] for img_name in common_image_names])
        combined_text_fin=np.concatenate((simple_rnn_embeddings, text_gru_embeddings, lstm_embeddings), axis=1)
        #combined_image_emb_fin=combined_emb_temp[[dataset_image_names.index(img) for img in dataset_image_names]]
        


    if which_kind=='combined':
        combined_embeddings_dataset=np.concatenate((combined_image_embeddings, combined_text_fin), axis=1)
        return combined_embeddings_dataset,common_image_names
    elif which_kind=='text':
        return combined_image_embeddings,common_image_names
    elif which_kind=='image':
        return combined_text_fin,common_image_names


#def get_data_text_embeddings(common_image_names):
    '''Creates a varaible that contains all concatenated text embeddings for our dataset

        Args: None
        Returns: np.array
    
    '''

    
    
    
    
    # Combine text embeddings, same logic as for image
    

    #return combined_text_fin


def generate_emb_ext(which_kind):
    '''
    Function to generate text, image or combined embeddings
    (str)->(np.darray,str)
     Args:
        which_kind (str): One of 'combined', 'image', or 'text'.
            'image' will return concatenated image embeddings from VGG, ResNet, Inception, and DenseNet.
            'text' will return concatenated text embeddings from SimpleRNN, GRU, and LSTM.
            'combined' will return concatenated image + text embeddings.

    '''

    #this is for the location of the outsoursed images choose an image
    application_window=tk.Tk()
    application_window.attributes("-topmost",True)
    application_window.withdraw()

    filepath = filedialog.askopenfilename()
    print("Selected file path:", filepath)

    #external_image_path = r'C:\Users\Kamilla\Documents\Final Project\fashion-dataset\outsourced_images\tshirt\3.jpg'
    if which_kind=='combined' or which_kind=='image':
    
        vgg_emb_external=extract_vgg_embeddings(filepath)
        resnet_emb_external=extract_resnet_embeddings(filepath)
        inception_emb_external=extract_inception_embeddings(filepath)
        densenet_emb_external=extract_densenet_embeddings(filepath)
        # Combine embeddings for the external image
        combined_embedding_img=np.concatenate(
            (vgg_emb_external, resnet_emb_external, inception_emb_external, densenet_emb_external))

    if which_kind=='combined' or which_kind=='text':
        #load all the external text concatenations
        #this file should be created prior!
        with open('outsourced_pickle.pkl', 'rb') as file:
            text_embeddings_ext = pickle.load(file)

        img_name=filepath.split('/')[-1]
        simple_rnn_embedding=text_embeddings_ext['simpleRnn'][img_name]
        gru_embedding=text_embeddings_ext['gru'][img_name]
        lstm_embedding=text_embeddings_ext['lstm'][img_name]
        # Combine text embeddings
        combined_text_embedding=np.concatenate((simple_rnn_embedding, gru_embedding, lstm_embedding))
    if which_kind=='combined':
        
        #embeddings for both images and text are combined
        combined_embedding_external=np.concatenate(
        (combined_embedding_img, combined_text_embedding))
    
        return combined_embedding_external,filepath
    elif which_kind=='text':
        return combined_text_embedding,filepath
    elif which_kind=='image':
        return combined_embedding_img,filepath

def normalize_all(comb_dat,combined_ext):


    #normalization and conversion to float32 since otherwise we get a memory error
    #by converting to float32 we reduce memory by like half
    normalized_emb_dat=normalize(comb_dat)
    normalized_emb_dat=normalized_emb_dat.astype('float32')
    combined_normalized_fin=normalize([combined_ext])[0].astype('float32')

    return normalized_emb_dat,combined_normalized_fin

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


def get_reccomendation(comb_dat,comb_ext,names,imgname):


    application_window=tk.Tk()
    application_window.attributes("-topmost",True)
    application_window.withdraw()
    #this is the directory of our datasetimages
    filepath=filedialog.askdirectory()
    knn_model = NearestNeighbors(n_neighbors=5, metric='cosine')
    knn_model.fit(comb_dat)

    distances, indices = knn_model.kneighbors([comb_ext])

    # Get the recommended image names
    recommended_images = [names[idx] for idx in indices[0]]

    print("Recommended images:", recommended_images)
    print("Distances:", distances)
    
    display_images(imgname, recommended_images, filepath,'combined')

    return recommended_images,distances


def sep_model(model_name, embeddings, img_names, exc, img_dir):
   #this image was exluded from the dataset
    exclude_idx=img_names.index(exc)
    train_embedding=embeddings[exclude_idx]
    fit_mask=np.ones(len(img_names), dtype=bool)
    fit_mask[exclude_idx]=False
    fit_embeddings=embeddings[fit_mask]
    fit_image_names=[name for i, name in enumerate(img_names) if fit_mask[i]]
    
    # Fit KNN model
    nn=NearestNeighbors(n_neighbors=5, metric='cosine')
    nn.fit(fit_embeddings)

    distances,indices=nn.kneighbors([train_embedding])
    recommended_images=[fit_image_names[idx] for idx in indices[0]]
    avg_distance=np.mean(distances)

    print(f"Model: {model_name}-only")
    print("Image name of the top 5 nearest neighbors:", recommended_images)
    print("Distances to the top 5 nearest neighbors:", distances)
    print("Average Distance: ", avg_distance)


    # Display images
    display_images(exc, recommended_images, img_dir, f"{model_name}-only")
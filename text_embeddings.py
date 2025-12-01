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

import torch.nn as nn
#simple RNN with LSTM
class TextRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, padding_idx):
        super(TextRNN, self).__init__()
        self.embedding=nn.Embedding(vocab_size,embedding_dim,padding_idx=padding_idx)
        self.lstm=nn.LSTM(embedding_dim, hidden_dim,batch_first=True)
        self.fc=nn.Linear(hidden_dim,32) 

    def forward(self, x):
        embedded=self.embedding(x)
        output,(hidden, _)=self.lstm(embedded)
        # Use the last hidden state,dont fiorget
        embedding=self.fc(hidden[-1])
        return embedding
    

    #simple RNN
class SimpleRNN(nn.Module):
    def __init__(self,vocab_size,embedding_dim,hidden_dim,padding_idx):
        super(SimpleRNN,self).__init__()
        self.embedding=nn.Embedding(vocab_size,embedding_dim,padding_idx=padding_idx)
        self.rnn=nn.RNN(embedding_dim,hidden_dim,batch_first=True)
        self.fc=nn.Linear(hidden_dim,32)
    def forward(self,x):
        embedded=self.embedding(x)
        output,hidden=self.rnn(embedded)
        return self.fc(hidden[-1])
    

class TextGRU(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, padding_idx):
        super(TextGRU, self).__init__()
        self.embedding=nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.gru=nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.fc=nn.Linear(hidden_dim, 32)

    def forward(self, x):
        embedded=self.embedding(x)
        output,hidden=self.gru(embedded)
        return self.fc(hidden[-1])



def extract_product_info(product_data):
    # Initialize a dictionary to store extracted information
    #we wont extract everything, since a lot of the data is useless(like inventory info etc)
    extracted_info={}
    
    #try:
    data=product_data.get('data', {})
    
    # Extract the info that we need(this is main thing)
    product_name = data.get('productDisplayName', '')
    brand_name = data.get('brandName', '')
    
    # Extract product description
    desc_html=data.get('productDescriptors', {}).get('description', {}).get('value', '')
    style_html=data.get('productDescriptors', {}).get('style_note', {}).get('value', '')
    
    # Remove HTML tags from descriptions(that is very annoying I think in some cases it still stays)
    from bs4 import BeautifulSoup
    desc=BeautifulSoup(desc_html, "html.parser").get_text()
    style=BeautifulSoup(style_html, "html.parser").get_text()

    # Combine
    combined_text=f"{product_name} {brand_name} {desc} {style}"
    # Extract image URLs
    #i will store the image URLs so that it is easy to combine 
    #if we dont need it we wont use it
    style_images = data.get('styleImages', {})
    default_image_url = style_images.get('default', {}).get('imageURL', '')
    front_image_url = style_images.get('front', {}).get('imageURL', '')
    back_image_url = style_images.get('back', {}).get('imageURL', '')
    #get the actual name of the pic
    image_name=str(data['id'])+".jpg"

    
    # fill the dictionary
    extracted_info['product_name']=product_name
    extracted_info['brand_name']=brand_name
    extracted_info['description']=desc
    extracted_info['style']=style
    extracted_info['combined_text']=combined_text
    extracted_info['default_image_url']=default_image_url
    extracted_info['front_image_url']=front_image_url
    extracted_info['back_image_url']=back_image_url
    extracted_info['image_name']=image_name
        
    #except Exception as e:
        #print(f"Error processing product: {e}")
    
    return extracted_info

def clean_text(text):
    import re
    text=text.lower()
    # Remove URLs AGAIN
    text=re.sub(r'http\S+|www\S+|https\S+', '', text)
    text=re.sub(r'[^a-zA-Z\s]', '', text)
    text=re.sub(r'\s+', ' ', text).strip()
    return text

def reduce_size(output):
    for key in output:
        tensor_data=output[key]
        tensor_data=tensor_data.cpu()
        numpy_array=tensor_data.numpy()
        numpy_array=numpy_array.astype('float16')
        output[key]=numpy_array
    return output

def extract_data_func(all_json_data):
    extracted_data_list=[]
    for product_data in all_json_data:
    #for product_data in data:
        extracted_info=extract_product_info(product_data)
        extracted_data_list.append(extracted_info)

    for item in extracted_data_list:
        combined_text=item.get('combined_text', '')
        cleaned_text=clean_text(combined_text)
        item['cleaned_text']=cleaned_text


    #load the stop words
    stop_words=set(stopwords.words('english'))
    lemmatizer=WordNetLemmatizer()


    for item in extracted_data_list:
        cleaned_text = item.get('cleaned_text', '')
        tokens = word_tokenize(cleaned_text)
        tokens = [word for word in tokens if word not in stop_words]
        lemmatized_tokens=[lemmatizer.lemmatize(word) for word in tokens]
        processed_text=' '.join(lemmatized_tokens)
        item['processed_text']=processed_text
    processed_texts = [item['processed_text'] for item in extracted_data_list]

    from torchtext.data.utils import get_tokenizer
    from torchtext.vocab import build_vocab_from_iterator

    

    tokenizer=get_tokenizer('basic_english')
    def yield_tokens(data_iter):
        for text in data_iter:
            yield tokenizer(text)

    vocab=build_vocab_from_iterator(yield_tokens(processed_texts), specials=["<unk>", "<pad>"])
    vocab.set_default_index(vocab["<unk>"])

    from torch.nn.utils.rnn import pad_sequence
    import torch
    #for now put 50
    max_length=50 
    PAD_IDX=vocab["<pad>"]
    text_sequences=[torch.tensor(vocab(tokenizer(text)), dtype=torch.long)[:max_length] for text in processed_texts]
    padded_sequences=pad_sequence(text_sequences, batch_first=True, padding_value=PAD_IDX)

    # start mthe model
    vocab_size=len(vocab)
    embedding_dim=128
    hidden_dim=64
    model=TextRNN(vocab_size, embedding_dim, hidden_dim, padding_idx=PAD_IDX)

    #my cpu is great enough
    #RNN|LSTM
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    padded_sequences=padded_sequences.to(device)
    #embeddings
    model.eval()
    with torch.no_grad():
        text_embeddings=model(padded_sequences)
    output_dict={extracted_data_list[i]['image_name']:text_embeddings[i] for i in range(len(text_embeddings))}

    #GRU model 
    model = TextGRU(len(vocab), embedding_dim=128, hidden_dim=64, padding_idx=PAD_IDX)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    padded_sequences=padded_sequences.to(device)
    #embeddings
    model.eval()
    with torch.no_grad():
        text_embeddings=model(padded_sequences)
    output_dict1={extracted_data_list[i]['image_name']:text_embeddings[i] for i in range(len(text_embeddings))}

    #Simple RNN
    model=SimpleRNN(len(vocab),embedding_dim=128,hidden_dim=64,padding_idx=PAD_IDX)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    padded_sequences=padded_sequences.to(device)
    #embeddings
    model.eval()
    with torch.no_grad():
        text_embeddings=model(padded_sequences)
    output_dict2={extracted_data_list[i]['image_name']:text_embeddings[i] for i in range(len(text_embeddings))}

    #reducinog the size of the embeddings
    output_dict2=reduce_size(output_dict2)
    output_dict1=reduce_size(output_dict1)
    output_dict=reduce_size(output_dict)

    fin_output={'simpleRnn':output_dict2,'gru':output_dict1,'lstm':output_dict}
    file_name = input("Enter the name to save the file as (without extension and dont forget to distinsguish b/w datasets): ")+ ".pkl"
    #pickle_filename = 'final_var_text_embeddings.pkl'
    with open(file_name, 'wb') as file:
        pickle.dump(fin_output, file)
    


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 12 10:07:54 2022

@author: ayman
"""
import torch 
import torch.nn as nn 

class model(nn.Module):
    def __init__(self, 
                 name         = 'ConvNet',
                 channels_all = [1,64,128,256,256,256,128,64,1], 
                 kernel_size  = 3             , 
                 scale_all    = [1,1,1,1,2,2,2,2],
                 activation   = [torch.nn.PReLU()],
                 batchNorm    = [nn.BatchNorm2d],
                 paddingFirstLayer = (1,2),
                 ):
        
        super(model,self).__init__()
        layers = [] 
        self.name = name
        
        for counter in range(len(channels_all)-1):
            in_channels     = channels_all[counter]
            out_channels    = channels_all[counter+1]
            stride          = scale_all[counter]
               
            padding         = ([1 if scale_all[counter]==1 else 0] if counter!=1 else paddingFirstLayer)
            
            if counter in [0,1] :
                layers.extend([nn.Conv2d(in_channels=in_channels,out_channels=out_channels,kernel_size=3,stride = stride ,padding=padding),batchNorm[0](out_channels),nn.MaxPool2d(kernel_size=2,padding=0,stride =2),activation[0]])
            elif counter in [2,3]:
                layers.extend([nn.Conv2d(in_channels=in_channels,out_channels=out_channels,kernel_size=3,stride = stride ,padding=padding),batchNorm[0](out_channels),activation[0]])
            else:
                layers.extend([torch.nn.ConvTranspose2d(in_channels = in_channels, out_channels = out_channels,kernel_size=2,stride = stride ,padding=padding ),batchNorm[0](out_channels),activation[0]])
            
        self.model        =  nn.Sequential(*layers)        
        
    def forward(self,x):
        return self.model(x.unsqueeze(dim=1)).squeeze()
        
def get_model(model_path,device):
    model_keywords={
        'name':'ConvNet',
        'channels_all' : [1,64,128,256,256,256,128,64,1], 
        'kernel_size' : 3             , 
        'scale_all'   : [1,1,1,1,2,2,2,2],
        'activation'  : [torch.nn.PReLU()],
        'batchNorm'   : [nn.BatchNorm2d],
        'paddingFirstLayer' : (1,2),
    }   
    model_init = model(**model_keywords).double()
    model_init.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model_init = model_init.double().to(device).eval()
    return model_init
 
        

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
                 name         = 'FullyConnectedLayers',
                 channels_all = [256,128,128,1024,1024,4096], 
                 activation  = [nn.ReLU()],
                 batchNorm   = [nn.LayerNorm],
                 ):
        super(model,self).__init__()
        self.name = name
        layers = [] 
        
        for counter in range(len(channels_all)-1): 
            layers.extend([torch.nn.Linear(channels_all[counter],channels_all[counter+1]),batchNorm[0](channels_all[counter+1]),activation[0]])

        self.model        =  nn.Sequential(*layers)        
        
    def forward(self,x):
        return self.model(x)
        

        
        
        
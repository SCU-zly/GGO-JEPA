#!/usr/bin/python
# -*- coding: UTF-8 -*-

import numpy as np
import torch
import os
from torch.nn import DataParallel
import torch

from model import generate_model
from opts import parse_opts
from layers import *
from DataIter import GGODataIter
from torch.utils.data import DataLoader

import logging
from tqdm import tqdm
from glob import glob 
from torch.nn import functional as F
from einops import repeat

from sklearn.neighbors import KNeighborsRegressor


def reset_weights(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d) or isinstance(m, torch.nn.Linear):
            torch.nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
def init_vit_parameters(model):
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    model.apply(_init_weights)

    # Special initialization for positional embedding
    if hasattr(model, 'pos_embedding'):
        nn.init.normal_(model.pos_embedding, mean=0, std=0.02)

    # Special initialization for class token
    if hasattr(model, 'cls_token'):
        nn.init.normal_(model.cls_token, mean=0, std=0.02)

    # Special initialization for transformer encoder
    if hasattr(model, 'transformer'):
        for m in model.transformer.modules():
            if isinstance(m, nn.MultiheadAttention):
                nn.init.xavier_uniform_(m.in_proj_weight)
                nn.init.xavier_uniform_(m.out_proj.weight)

            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    return model

if __name__ == '__main__':
    try:
        # Initialize the opts
        opt = parse_opts()
        model_path = opt.model_path
        model, policies = generate_model(opt)
       
        th = float(opt.th) # 阈值
        print(f"************threhold:{th}*********************")
        #model init
        print("Loading pretrained parameters...")
        model = DataParallel(model.cuda())
        load_parameters = torch.load(model_path)['state_dict']
        model.load_state_dict(load_parameters)
        print("Loading successful !!!")      
        model.eval()
        print("model finished!!!")
        
        #model caculate
        inputs = torch.randn(1, 1, 16, 32, 32)
        inputs = inputs.cuda(non_blocking=True)
        out = model(inputs)
        print(f'*****output:{out}*****output shape{out.shape}*****')
        pred = torch.sigmoid(out[:, :])
        pred_arr = pred.data.cpu().numpy()
        print(f'*****pred:{pred}*****pred shape{pred.shape}*****')

        
    except Exception as e:
        print("some bad happened :{}".format(e))
        import pdb
        pdb.set_trace()

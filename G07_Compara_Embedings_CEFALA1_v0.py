#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 16:44:19 2025

@author: adelino
"""
import os
import pickle
import pandas as pd
import numpy as np
from scipy.spatial.distance import cosine # Para cálculo manual da distância de cosseno

CFPB_EMB_SOURCE_DIR = './CFPB_EMB/'
LOGISTIC_REGRESS_FILE = os.path.join(CFPB_EMB_SOURCE_DIR, 'logistic_regress.pty')
with open(LOGISTIC_REGRESS_FILE, 'rb') as handle:
    dict_LR = pickle.load(handle)

clf = dict_LR['LogReg']
ss_CFPB_E1xE2 = dict_LR['CosDist_SS']
ds_CFPB_E1xE2 = dict_LR['CosDIst_DD']
eer = dict_LR['EER']
thr = dict_LR['THR']
x_sup = dict_LR['X_SUP']
y_SO = dict_LR['Y_SS']
y_DO = dict_LR['Y_DS']


embeding_dir = './Embedding'

df_PDR = pd.read_parquet(os.path.join(embeding_dir,'PDR_embedding.parquet'))
df_QST = pd.read_parquet(os.path.join(embeding_dir,'QST_embedding.parquet'))
'''
Colunas de df_PDR e df_QST
# ['Locutor', 'Emissao', 'Amostra', 'Sintese', 'Opus', 'Embedding'],

PARÂMETROS
Diretorio
Mimetizador: 0 natual, 1 coqui-tts, 2 elevemlabs
Opus CODEC: 0 não, 1 sim
'''


full_comp_cols = ['L1','L2','LLR','median','data']

def compare_dataframes(dfL1,dfL2,pdrSint,qstSint,pdrOpus,qstOpus,file_name,verbose=True):
    df_PDR_COMP =  dfL1[ (dfL1['Sintese'] == pdrSint) & (dfL1['Opus'] == pdrOpus)].copy().reset_index(drop=True)
    df_QST_COMP =  dfL2[ (dfL2['Sintese'] == qstSint) & (dfL2['Opus'] == qstOpus)].copy().reset_index(drop=True)
    idxPDR = df_PDR_COMP['Locutor'].unique()
    idxQST = df_QST_COMP['Locutor'].unique()
    nTotal = len(idxPDR)*len(idxPDR)
    nFrac = int(0.1*nTotal)
    k_comps = 0
    fullCompList = []
    for idxP in idxPDR:
        df_PRD_LOC =  df_PDR_COMP[(df_PDR_COMP['Locutor'] == idxP)].copy().reset_index(drop=True)
        numPDR = df_PRD_LOC.shape[0]
        for idxQ in idxQST:
            df_QST_LOC =  df_QST_COMP[(df_QST_COMP['Locutor'] == idxQ)].copy().reset_index(drop=True)
            numQST = df_QST_LOC.shape[0]
            lstCOMP = []
            for iP in range(0,numPDR):
                emb_PRD = df_PRD_LOC.loc[iP,'Embedding']
                for iQ in range(0,numQST):
                    emb_QST = df_QST_LOC.loc[iQ,'Embedding']
                    manual_score_cos_1_2 = cosine(emb_PRD, emb_QST)    
                    lstCOMP.append(manual_score_cos_1_2)
            c_median = np.median(lstCOMP)
            pred_prob = clf.predict_log_proba(np.array([c_median]).reshape(-1, 1))
            LLR_comp =  pred_prob[:,1] - pred_prob[:,0]
            fullCompList.append([idxP,idxQ,LLR_comp,c_median,lstCOMP])
            k_comps +=1
            if verbose and (k_comps%nFrac == 0):
                print(f" Comparados {k_comps} de {nTotal}...")
    df_Comp = pd.DataFrame(fullCompList,columns=full_comp_cols)
    df_Comp.to_parquet(os.path.join(embeding_dir,file_name))        
    return df_Comp

# -----------------------------------------------------------------------------
result_files = ['NAT_PCM_x_NAT_PCM_comparison.parquet',
                'NAT_PCM_x_COQ_PCM_comparison.parquet',
                'NAT_PCM_x_EEL_PCM_comparison.parquet',
                'NAT_OPS_x_NAT_OPS_comparison.parquet',
                'NAT_OPS_x_COQ_OPS_comparison.parquet',
                'NAT_OPS_x_EEL_OPS_comparison.parquet']
COMPARE_NAT_PCM_x_NAT_PCM = False
if (COMPARE_NAT_PCM_x_NAT_PCM):
    compare_dataframes(df_PDR,df_QST,0,0,0,0,result_files[0])

COMPARE_NAT_PCM_x_COQ_PCM = False
if (COMPARE_NAT_PCM_x_COQ_PCM):
    compare_dataframes(df_PDR,df_QST,0,1,0,0,result_files[1])

COMPARE_NAT_PCM_x_ELL_PCM = False
if (COMPARE_NAT_PCM_x_ELL_PCM):
    compare_dataframes(df_PDR,df_QST,0,2,0,0,result_files[2])

COMPARE_NAT_OPS_x_NAT_OPS = True
if (COMPARE_NAT_OPS_x_NAT_OPS):
    compare_dataframes(df_PDR,df_QST,0,0,1,1,result_files[3])

COMPARE_NAT_OPS_x_COQ_OPS = False
if (COMPARE_NAT_OPS_x_COQ_OPS):
    compare_dataframes(df_PDR,df_QST,0,1,1,1,result_files[4])

COMPARE_NAT_OPS_x_ELL_OPS = False
if (COMPARE_NAT_OPS_x_ELL_OPS):
    compare_dataframes(df_PDR,df_QST,0,2,1,1,result_files[5])

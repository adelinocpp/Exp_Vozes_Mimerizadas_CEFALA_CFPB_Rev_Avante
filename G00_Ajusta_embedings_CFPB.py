#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  8 11:30:57 2025

@author: adelino
"""
import pickle

CFPB_EMB_SOURCE_DIR = './CFPB_EMB/'
ECAPA_CFPB_E1 = CFPB_EMB_SOURCE_DIR + 'Vetores_Ecapa_df_CFPB_E1_10s.pkl'
ECAPA_CFPB_E2 = CFPB_EMB_SOURCE_DIR + 'Vetores_Ecapa_df_CFPB_E2_10s.pkl'

if not 'Vetores_Ecapa_df_CFPB_E1_10s' in locals():
    Vetores_Ecapa_df_CFPB_E1_10s= pickle.load(open(ECAPA_CFPB_E1,'rb'))
if not 'Vetores_Ecapa_df_CFPB_E2_10s' in locals():
    Vetores_Ecapa_df_CFPB_E2_10s= pickle.load(open(ECAPA_CFPB_E2,'rb'))
    
# Save to a more stable format
ECAPA_CFPB_E1_pqt = ECAPA_CFPB_E1.replace('.pkl','.parquet')
ECAPA_CFPB_E1_csv = ECAPA_CFPB_E1.replace('.pkl','.csv')
for i in range(0,Vetores_Ecapa_df_CFPB_E1_10s.shape[0]):
    Vetores_Ecapa_df_CFPB_E1_10s['embedding'][i] = Vetores_Ecapa_df_CFPB_E1_10s['embedding'][i].numpy().ravel()
    
Vetores_Ecapa_df_CFPB_E1_10s.to_parquet(ECAPA_CFPB_E1_pqt)
Vetores_Ecapa_df_CFPB_E1_10s.to_csv(ECAPA_CFPB_E1_csv, index=False, sep='\t')

for i in range(0,Vetores_Ecapa_df_CFPB_E2_10s.shape[0]):
    Vetores_Ecapa_df_CFPB_E2_10s['embedding'][i] = Vetores_Ecapa_df_CFPB_E2_10s['embedding'][i].numpy().ravel()
    
ECAPA_CFPB_E2_pqt = ECAPA_CFPB_E2.replace('.pkl','.parquet')
ECAPA_CFPB_E2_csv = ECAPA_CFPB_E2.replace('.pkl','.csv')
Vetores_Ecapa_df_CFPB_E2_10s.to_parquet(ECAPA_CFPB_E2_pqt)
Vetores_Ecapa_df_CFPB_E2_10s.to_csv(ECAPA_CFPB_E2_csv, index=False, sep='\t')
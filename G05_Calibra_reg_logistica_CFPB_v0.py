#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  8 09:49:28 2025

@author: adelino

conda create --name sb_env python=3.10
conda activate sb_env

PARA CPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

PARA GPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 # Para CUDA 11.8


pip install speechbrain

DO github
pip install git+https://github.com/speechbrain/speechbrain.git@develop

em Westeros rodar com sb_env12

"""
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier, SpeakerRecognition # Importa SpeakerRecognition
# from speechbrain.processing.PLDA_LDA import PLDA, Ndx, StatObject_SB, fast_PLDA_scoring
import numpy as np
import pandas as pd
import os
from scipy.spatial.distance import cosine # Para cálculo manual da distância de cosseno
import pickle
from sklearn.linear_model import LogisticRegression
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from sklearn.metrics import roc_curve
from scipy.stats import gaussian_kde
import sys
from utils import comparacoes_nxn, cllr, norm_ZO, ece_curve


COMPUTE_LOG_REGRESS = True
CFPB_EMB_SOURCE_DIR = './CFPB_EMB/'
LOGISTIC_REGRESS_FILE = os.path.join(CFPB_EMB_SOURCE_DIR, 'logistic_regress.pty')
if (COMPUTE_LOG_REGRESS):
    print(" --- (V) Etapa 1: Cálculo do modelo de regressão logistica.")
    # ECAPA_CFPB_E1 = CFPB_EMB_SOURCE_DIR + 'Vetores_Ecapa_df_CFPB_E1_10s.pkl'
    # ECAPA_CFPB_E2 = CFPB_EMB_SOURCE_DIR + 'Vetores_Ecapa_df_CFPB_E2_10s.pkl'
    
    # if not 'Vetores_Ecapa_df_CFPB_E1_10s' in locals():
    #     Vetores_Ecapa_df_CFPB_E1_10s= pickle.load(open(ECAPA_CFPB_E1,'rb'))
    # if not 'Vetores_Ecapa_df_CFPB_E2_10s' in locals():
    #     Vetores_Ecapa_df_CFPB_E2_10s= pickle.load(open(ECAPA_CFPB_E2,'rb'))
    ECAPA_CFPB_E1_csv = CFPB_EMB_SOURCE_DIR + 'Vetores_Ecapa_df_CFPB_E1_10s.parquet'
    ECAPA_CFPB_E2_csv = CFPB_EMB_SOURCE_DIR + 'Vetores_Ecapa_df_CFPB_E2_10s.parquet'
    Vetores_Ecapa_df_CFPB_E1_10s= pd.read_parquet(ECAPA_CFPB_E1_csv)
    Vetores_Ecapa_df_CFPB_E2_10s= pd.read_parquet(ECAPA_CFPB_E2_csv)
    
    Vetores_Ecapa_df_CFPB_E1_10s.nome[1][9:18]    
    Vetores_Ecapa_df_CFPB_E2_10s.nome[1][9:18]
    print("Comparação entre CFPB \"padrao\" e \"questionado\" no CFPB")
    comp,ss_CFPB_E1xE2,ds_CFPB_E1xE2 = comparacoes_nxn(Vetores_Ecapa_df_CFPB_E1_10s,9,18,Vetores_Ecapa_df_CFPB_E2_10s,9,18)

    # --- calcula a regressão logistica
    y_log_reg = np.concatenate((np.ones((len(ss_CFPB_E1xE2),)),np.zeros((len(ds_CFPB_E1xE2),))))
    x_log_reg = np.concatenate((ss_CFPB_E1xE2,ds_CFPB_E1xE2)).reshape(-1, 1)    
    SS_IDX = (y_log_reg == 1).nonzero()[0]
    DS_IDX = (y_log_reg == 0).nonzero()[0]
    
    clf = LogisticRegression(random_state=0, class_weight='balanced').fit(x_log_reg, y_log_reg)
    pred_prob = clf.predict_log_proba(x_log_reg)
    prob_ratio = pred_prob[:,1] - pred_prob[:,0]
    
    ss_CFPB_E1xE2_log = prob_ratio[SS_IDX]
    ds_CFPB_E1xE2_log = prob_ratio[DS_IDX]
    # --- Emcapsular calculo EER --------------------------------------------------
    fpr, tpr, thresholds = roc_curve(y_log_reg, prob_ratio, pos_label=1)
    eer = brentq(lambda x : 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    thresh = interp1d(fpr, thresholds)(eer) 
    
    x_data = np.concatenate((ss_CFPB_E1xE2_log,ds_CFPB_E1xE2_log))
    stdx = np.std(x_data)
    minx = np.min(x_data)
    maxx = np.max(x_data)
    y_data = np.concatenate((np.ones(ss_CFPB_E1xE2_log.shape),np.zeros(ds_CFPB_E1xE2_log.shape)))
  
    # --- densidades
    x_sup = np.linspace(minx-0.25*stdx,maxx+0.25*stdx,400)
    kde_SO = gaussian_kde(ss_CFPB_E1xE2_log, bw_method=0.25)
    y_SO = kde_SO.pdf(x_sup)
    cy_SO = norm_ZO(np.array([kde_SO.integrate_box_1d(minx,x) for x in x_sup]))
    kde_DO = gaussian_kde(ds_CFPB_E1xE2_log, bw_method=0.25)
    y_DO = kde_DO.pdf(x_sup)
    cy_DO = norm_ZO(1 - np.array([kde_DO.integrate_box_1d(minx,x) for x in x_sup]))

    # --- Metricas
    
    # cllr_n, ss_leave_lrs, ds_leave_lrs = cllr(x_sup,ss_CFPB_E1xE2_log,cy_SO,ds_CFPB_E1xE2_log,cy_DO)
    cllr_n = cllr(ss_CFPB_E1xE2_log,ds_CFPB_E1xE2_log)
    # x_PR, ECE, ECE_ref = ece_curve(x_sup,SampleSO,y_SO,SampleDO,y_DO)

    dict_LR = {}
    dict_LR['LogReg'] = clf
    dict_LR['CosDist_SS'] = ss_CFPB_E1xE2
    dict_LR['CosDIst_DD'] = ds_CFPB_E1xE2
    dict_LR['EER'] = eer
    dict_LR['THR'] = thresh
    dict_LR['CLLR'] = cllr_n
    dict_LR['X_SUP'] = x_sup
    dict_LR['Y_SS'] = y_SO
    dict_LR['Y_DS'] = y_DO
    dict_LR['SS_log'] = ss_CFPB_E1xE2_log
    dict_LR['DS_log'] = ds_CFPB_E1xE2_log
    with open(LOGISTIC_REGRESS_FILE, 'wb') as handle:
        pickle.dump(dict_LR, handle, protocol=pickle.HIGHEST_PROTOCOL)
else:
    with open(LOGISTIC_REGRESS_FILE, 'rb') as handle:
        dict_LR = pickle.load(handle)
    print(" --- (X) Etapa 1: Modelo de regressão logistica carregado com sucesso.")

# -----------------------------------------------------------------------------



sys.exit(" --- DEPURA ----")
audio_path_1 = "./CEFALA1_Separados/Locutor_0001M_01.wav"
audio_path_2 = "./CEFALA1_Separados/Locutor_0001M_02.wav"
audio_path_3 = "./CEFALA1_coqui_tts/Locutor_0001M_CQ_02.wav"

MODEL_SAVE_DIR = "speechbrain_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# Dispositivo para inferência (cuda para GPU, cpu para CPU)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Usando dispositivo: {device}")

# --- Etapa 1: Extração de Embeddings (Modelos de Locutor) ---
print("\n--- Etapa 1: Extraindo Embeddings de Locutor ---")

# Carregar o modelo de classificação de locutor (ECAPA-TDNN)
# O 'savedir' garante que o modelo seja salvo localmente após o primeiro download.
try:
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=os.path.join(MODEL_SAVE_DIR, "spkrec-ecapa-voxceleb"),
        run_opts={"device": device}
    )
    print(f"Modelo ECAPA-TDNN carregado com sucesso. Salvo em: {os.path.join(MODEL_SAVE_DIR, 'spkrec-ecapa-voxceleb')}")
except Exception as e:
    print(f"Erro ao carregar o modelo ECAPA-TDNN: {e}")
    print("Certifique-se de ter conexão com a internet para o primeiro download do modelo.")
    exit()

def get_speaker_embedding(audio_path, classifier_model):
    """Carrega um arquivo de áudio e extrai o embedding do locutor."""
    try:
        signal, fs = torchaudio.load(audio_path)
        # Reamostrar para 16kHz se necessário, pois o modelo ECAPA-TDNN espera 16kHz
        if fs != 16000:
            print(f"Aviso: Áudio '{os.path.basename(audio_path)}' tem {fs}Hz. Reamostrando para 16kHz.")
            resampler = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000).to(device)
            signal = resampler(signal)
            fs = 16000
        
        # Adiciona uma dimensão de batch se for um único áudio
        if signal.ndim == 1:
            signal = signal.unsqueeze(0)
        
        # Move o sinal para o dispositivo correto
        signal = signal.to(device)

        # Extrai o embedding
        with torch.no_grad():
            embeddings = classifier_model.encode_batch(signal)
        
        # Retorna o embedding como um tensor NumPy
        return embeddings.squeeze(0).cpu().numpy()
    except Exception as e:
        print(f"Erro ao processar o áudio {audio_path}: {e}")
        return None

# Extrair embeddings para os áudios
embedding_1 = get_speaker_embedding(audio_path_1, classifier)
embedding_2 = get_speaker_embedding(audio_path_2, classifier)
embedding_3 = get_speaker_embedding(audio_path_3, classifier)

if embedding_1 is None or embedding_2 is None or embedding_3 is None:
    print("Não foi possível extrair todos os embeddings. Verifique os caminhos dos arquivos e o formato.")
    exit()

print(f"Embedding 1 (referência) shape: {embedding_1.shape}")
print(f"Embedding 2 (comparar) shape: {embedding_2.shape}")
print(f"Embedding 3 (diferente) shape: {embedding_3.shape}")


print("\n--- Etapa 2.1: Comparação por Distância de Cosseno ---")

# Opção A: Usando a classe SpeakerRecognition do SpeechBrain (recomendado para verificação)
# Esta classe já lida com a extração de embeddings e cálculo da distância de cosseno.
try:
    verifier = SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=os.path.join(MODEL_SAVE_DIR, "spkrec-ecapa-voxceleb"), # Reusa o mesmo savedir
        run_opts={"device": device}
    )
    print("Modelo de Verificação de Locutor (para cosseno) carregado com sucesso.")

    score_cos_1_2_sb, prediction_1_2_sb = verifier.verify_files(audio_path_1, audio_path_2)
    score_cos_1_3_sb, prediction_1_3_sb = verifier.verify_files(audio_path_1, audio_path_3)

    print(f"SpeechBrain (verify_files) - Comparando '{os.path.basename(audio_path_1)}' e '{os.path.basename(audio_path_2)}':")
    print(f"  Score de similaridade (distância de cosseno): {score_cos_1_2_sb.item():.4f}")
    print(f"  Previsão (0=diferente, 1=mesmo locutor): {prediction_1_2_sb.item()}")

    print(f"SpeechBrain (verify_files) - Comparando '{os.path.basename(audio_path_1)}' e '{os.path.basename(audio_path_3)}':")
    print(f"  Score de similaridade (distância de cosseno): {score_cos_1_3_sb.item():.4f}")
    print(f"  Previsão (0=diferente, 1=mesmo locutor): {prediction_1_3_sb.item()}")

except Exception as e:
    print(f"Erro ao realizar verificação com SpeakerRecognition.verify_files: {e}")

# Opção B: Cálculo manual da distância de cosseno entre os embeddings extraídos
# (Para fins de demonstração e entendimento, mas a Opção A é mais robusta para verificação)
print("\nCálculo manual da distância de cosseno entre embeddings:")
# A distância de cosseno varia de 0 (similar) a 1 (dissimilar).
# A similaridade de cosseno varia de -1 (oposto) a 1 (similar).
# score = 1 - distância de cosseno.
manual_score_cos_1_2 = 1 - cosine(embedding_1.ravel(), embedding_2.ravel())
manual_score_cos_1_3 = 1 - cosine(embedding_1.ravel(), embedding_3.ravel())

print(f"Manual - Comparando '{os.path.basename(audio_path_1)}' e '{os.path.basename(audio_path_2)}':")
print(f"  Similaridade de Cosseno: {manual_score_cos_1_2:.4f}")

print(f"Manual - Comparando '{os.path.basename(audio_path_1)}' e '{os.path.basename(audio_path_3)}':")
print(f"  Similaridade de Cosseno: {manual_score_cos_1_3:.4f}")
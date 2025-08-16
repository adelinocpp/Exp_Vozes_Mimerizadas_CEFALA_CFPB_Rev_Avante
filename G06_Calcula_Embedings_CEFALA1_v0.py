#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  8 09:49:28 2025

@author: adelino

conda create --name sb_env python=3.10
conda activate sb_env
conda activate sb_env12

PARA CPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

PARA GPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 # Para CUDA 11.8


pip install speechbrain

DO github
pip install git+https://github.com/speechbrain/speechbrain.git@develop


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
from utils import comparacoes_nxn, cllr, norm_ZO, ece_curve, list_contend, sub_sample_audio, limpar_diretorio
import re
# =============================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Usando dispositivo: {device}")
# =============================================================================
print("\n--- Etapa 1: Extraindo Embeddings de Locutor ---")
MODEL_SAVE_DIR = "speechbrain_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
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
# =============================================================================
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
        return embeddings.squeeze(0).cpu().numpy().ravel()
    except Exception as e:
        print(f"Erro ao processar o áudio {audio_path}: {e}")
        return None
# =============================================================================    
''' PARÂMETROS
Diretorio
Mimetizador: 0 natual, 1 coqui-tts, 2 elevemlabs
Opus CODEC: 0 não, 1 sim
'''
lst_qst_source = [('CEFALA1_Separados',0,0),  ('CEFALA1_Separados_opus',0,1),
                   ('CEFALA1_coqui_tts',1,0),  ('CEFALA1_coqui_tts_opus',1,1),
                   ('CEFALA1_elevenlabs',2,0), ('CEFALA1_elevenlabs_opus',2,1)]

lst_pdr_source = [('CEFALA1_Separados',0,0),  ('CEFALA1_Separados_opus',0,1)]

embeding_dir = './Embedding'
TEMP_DIR = './temp_dir'
nSecBySubSample = 10
sb_rate = 16000
int16_max = 32768
padrao_n_locutor = r"_(\d{4})"
padrao_n_emissao = r"_(\d{2})\."
col_name = ['Locutor','Emissao','Amostra','Sintese','Opus','Embedding']
# Emissão: 1: fala espontanes, 2: texto, 3: frases
COMPUTE_PDR_EMBEDDING = False
if (COMPUTE_PDR_EMBEDDING):
    limpar_diretorio(TEMP_DIR)
    lst_PDR = []
    for prd_path, pdr_sintetizer, pdr_opus in lst_pdr_source:
        print(f" --- Inicio do diretório {prd_path} ---")
        wav_pdr_list = list_contend(prd_path,("_01.wav",))
        for idxL, pdr_file in enumerate(wav_pdr_list):
            lst_pdr_file = sub_sample_audio(pdr_file,TEMP_DIR)
            match1 = re.search(padrao_n_locutor, pdr_file.split("/")[-1])
            nLOC = int(match1.group(1))
            for idx, each_file in enumerate(lst_pdr_file):
                embedding = get_speaker_embedding(each_file, classifier)
                if embedding is not None:
                    lst_PDR.append([nLOC,1,idx,pdr_sintetizer,pdr_opus,embedding])
            limpar_diretorio(TEMP_DIR)
            if (idxL % 25) == 0:
                print(f" --- Finalizado {idxL+1} de {len(wav_pdr_list)}")
        print(f" --- Finalizado diretório {prd_path}")
    df_PDR = pd.DataFrame(lst_PDR,columns=col_name)
    df_PDR.to_parquet(os.path.join(embeding_dir,'PDR_embedding.parquet'))


COMPUTE_QST_EMBEDDING = True
if (COMPUTE_QST_EMBEDDING):
    limpar_diretorio(TEMP_DIR)
    lst_QST = []
    for qst_path, qst_sintetizer, qst_opus in lst_qst_source:
        print(f" --- Inicio do diretório {qst_path} ---")
        wav_qst_list = list_contend(qst_path,("_02.wav","_03.wav",))
        for idxL, qst_file in enumerate(wav_qst_list):
            lst_qst_file = sub_sample_audio(qst_file,TEMP_DIR)
            match1 = re.search(padrao_n_locutor, qst_file.split("/")[-1])
            match2 = re.search(padrao_n_emissao, qst_file.split("/")[-1])
            nLOC = int(match1.group(1))
            nEmissao = int(match2.group(1))
            for idx, each_file in enumerate(lst_qst_file):
                embedding = get_speaker_embedding(each_file, classifier)
                if embedding is not None:
                    lst_QST.append([nLOC,nEmissao,idx,qst_sintetizer,qst_opus,embedding])    
            limpar_diretorio(TEMP_DIR)
            if (idxL % 25) == 0:
                print(f" --- Finalizado {idxL+1} de {len(wav_qst_list)}")
        print(f" --- Finalizado diretório {qst_path}")
df_QST = pd.DataFrame(lst_QST,columns=col_name)
df_QST.to_parquet(os.path.join(embeding_dir,'QST_embedding.parquet'))        
        
        # manual_score_cos_1_2 = 1 - cosine(embedding_1.ravel(), embedding_2.ravel())
        
        
# Extrair embeddings para os áudios
# embedding_1 = get_speaker_embedding(audio_path_1, classifier)
# embedding_2 = get_speaker_embedding(audio_path_2, classifier)
# embedding_3 = get_speaker_embedding(audio_path_3, classifier)
'''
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
'''
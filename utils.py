#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  8 08:30:00 2025

@author: adelino
"""
import numpy as np
import os
from tqdm import tqdm
from scipy.spatial.distance import cosine # Para cálculo manual da distância de cosseno
from scipy.interpolate import interp1d
from scipy.io import wavfile
from scipy import signal
import math
import vad
from pathlib import Path
import librosa
import shutil
# -----------------------------------------------------------------------------
def list_contend(folder='./', pattern=()):
    pattern = tuple([x.upper() for x in pattern])
    full_list = []
    for ext in pattern:
        list_files = [os.path.join(root, name)
                 for root, dirs, files in os.walk(folder)
                     for name in files
                         if name.upper().endswith(ext)]
        full_list = full_list + list_files
    full_list.sort()
    return full_list

# -----------------------------------------------------------------------------
def comparacoes_nxn(vetor1,indice1_1,indice1_2,vetor2,indice2_1,indice2_2):
    comparacoes = {}
    j=0
    ss=[]
    ds=[]
    number_of_sounds_vetor1 = len(vetor1.nome)
    number_of_sounds_vetor2 = len(vetor2.nome)
    sound_list_vetor1=list(vetor1.nome)
    sound_list_vetor2=list(vetor2.nome)
    indice1_1=int(indice1_1)
    indice1_2=int(indice1_2)
    indice2_1=int(indice2_1)
    indice2_2=int(indice2_2)    
    for i,snd in tqdm(enumerate (sound_list_vetor1[:number_of_sounds_vetor1])):
        identity1 = snd[indice1_1:indice1_2]    
        xa = np.array(vetor1[vetor1.nome == snd]['embedding'])[0]
        for snd2 in sound_list_vetor2[:number_of_sounds_vetor2]:
            identity2 = snd2[indice2_1:indice2_2]
            xb = np.array(vetor2[vetor2.nome == snd2]['embedding'])[0]
            score=cosine(xa,xb)
            comparacoes[j] = i, identity1, identity2, snd, snd2, float(score)
            if identity1 == identity2:
                ss.append(score)
            else:
                ds.append(score)  
            j=j+1
    return comparacoes,ss,ds
# -----------------------------------------------------------------------------
def cllr(sample_SO,sample_DO):
    # LR_SO = interp1d(x,kde_SO)(sample_SO)/interp1d(x,kde_DO)(sample_SO)
    # LR_DO = interp1d(x,kde_SO)(sample_DO)/interp1d(x,kde_DO)(sample_DO)
    LRSO = np.mean(np.log2(1+ 1/np.exp(sample_SO)))
    LRDO = np.mean(np.log2(1 + np.exp(sample_DO)))
    return 0.5*(LRSO + LRDO)
# -----------------------------------------------------------------------------
def norm_ZO(x):
    minx = np.min(x)
    maxx = np.max(x)
    return (x-minx)/(maxx - minx) + 1e-32
# -----------------------------------------------------------------------------
def ece_curve(x,sample_SO,kde_SO,sample_DO,kde_DO,x_PR=None):
    LR_SO = interp1d(x,kde_SO)(sample_SO)/interp1d(x,kde_DO)(sample_SO)
    LR_DO = interp1d(x,kde_SO)(sample_DO)/interp1d(x,kde_DO)(sample_DO)
    if (x_PR is None):
        x_PR = np.logspace(-2.5, 2.5, num=400, base=10)
    ECE = np.zeros(x_PR.shape)
    ECE_ref = np.zeros(x_PR.shape)
    for i, x in enumerate(x_PR):
        LRSO = (x/(1+x))*np.mean(np.log2(1+ 1/(LR_SO*x)))
        LRDO = (1/(1+x))*np.mean(np.log2(1 + LR_DO*x))
        ECE[i] = LRSO + LRDO
        ECE_ref[i] = (x/(1+x))*np.log2(1+ 1/x) + (1/(1+x))*np.log2(1 + x)
                 
    return x_PR, ECE, ECE_ref
# =============================================================================
# -----------------------------------------------------------------------------
def vadFrame2SampleBase(audio,sr,vad,win_length=0.025,hop_length=0.01):
    nData = len(audio)
    nVAD = len(vad)
    sbvad = np.zeros((nData,))
    nWlen = int(win_length*sr)
    nHlen = int(hop_length*sr)
    k = 0
    for idx in range(0,nData,nHlen):
        if (k < nVAD) and (vad[k] == 1):
            sbvad[idx:(idx+nWlen)] = 1
        k += 1
    return (sbvad == 1).nonzero()[0], (sbvad == 0).nonzero()[0]
# -----------------------------------------------------------------------------
def sub_sample_audio(AUDIO_IN, PATH_OUT, subSize=10, rate=16000):
    clip, sr = librosa.load(AUDIO_IN, sr=None) # Carrega com a taxa original
    # sr, clip = wavfile.read(AUDIO_IN)
    if (sr != rate):
        clip = librosa.resample(y=clip, orig_sr=sr, target_sr=rate)
        
    b, a = signal.butter(4, [80/rate,(rate-80)/rate], btype='bandpass')
    
    #fullTime = len(clip)/sr
    # --- extrai apenas as voz
    k = 1
    if (clip.dtype == np.int16):
        k = 32767
    if ((clip.dtype == np.int32) or (clip.dtype == np.float32)):
        k = 2147483647
    if (clip.dtype == np.uint8):
        k = 255
    clip_dither = clip + np.random.normal(0, 1/(k*3), len(clip))
    n_FFT = 2 ** math.ceil(math.log2(0.025*sr))
    vad_sohn = vad.VAD(clip_dither, sr, nFFT=n_FFT)
    vadIDX, noiseIDX = vadFrame2SampleBase(clip,sr,vad_sohn)            
    #noiseBass = np.std(clip[noiseIDX])/int16_max
    clip = clip[vadIDX]
    clip = signal.filtfilt(b, a, clip)
    vadTime = len(clip)/rate
    nSubSample = int(np.ceil(vadTime/subSize))
    nPtsBySubSample = subSize*rate
    file_base = Path(AUDIO_IN).stem
    file_list = []
    for i in range (0,nSubSample):
        idxIni = int(i*nPtsBySubSample)
        if (i + 1) < nSubSample:
            idxFim = int((i+1)*nPtsBySubSample)
        else:
            idxFim = int(vadTime*rate)
        sub_sample_filename = os.path.join(PATH_OUT,'{:}_{:03d}.wav'.format(file_base,i))
        file_list.append(sub_sample_filename)
        os.makedirs(PATH_OUT,exist_ok=True)
        data = np.iinfo(np.int16).max*clip[idxIni:idxFim]
        wavfile.write(sub_sample_filename, rate,data.astype(np.int16))
    return file_list 
# =============================================================================
# -----------------------------------------------------------------------------
def limpar_diretorio(caminho,verbose=False):
    """
    Remove todos os arquivos e subdiretórios de um diretório, 
    mantendo o diretório principal intacto.
    
    Parâmetros:
        caminho (str): Caminho absoluto do diretório a ser limpo
    """
    try:
        # Verifica se o caminho existe e é um diretório
        if not os.path.isdir(caminho):
            if (verbose):
                print(f"Erro: '{caminho}' não é um diretório válido")
            return

        # Lista todo o conteúdo do diretório
        for item in os.listdir(caminho):
            item_path = os.path.join(caminho, item)
            
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)  # Remove arquivos e links simbólicos
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)  # Remove subdiretórios e seu conteúdo
        if (verbose):
            print(f"Diretório limpo com sucesso: {caminho}")

    except Exception as e:
        if (verbose):
            print(f"Erro ao limpar diretório: {str(e)}")

# -----------------------------------------------------------------------------
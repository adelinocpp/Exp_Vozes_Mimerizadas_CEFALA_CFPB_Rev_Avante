#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 12:13:36 2025

@author: adelino
"""
import pickle
import os
# import sys
from scipy import stats
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway, tukey_hsd
from pirateplot import pirateplot
from utils import cllr
from scipy.stats import gaussian_kde
import warnings
warnings.filterwarnings('ignore')
# -----------------------------------------------------------------------------
def genDiffMeanTest(vecA,vecB,filename,extraComment):
    with open(filename, "w") as f:
        print("Teste se as medias de gastos de veiculos gasolina e diesel sao iguais:", file=f)
        print(extraComment, file=f)
        print("Teste de Kolmogorov-Smirnov. H0: distribuiçoes identicas.", file=f)
        ksTest = stats.ks_2samp(vecA,vecB)
        print("Valor-p: {:}".format(ksTest.pvalue), file=f)
        if (ksTest.pvalue < 0.05):
            print("Rejeitou H0 -> distribuiçoes diferentes.", file=f)
        else:
            print("Falhou em rejeitar H0 -> distribuiçoes iguais.", file=f)
        print("Teste de Levene. H0: variancias iguais:", file=f)
        resLev = stats.levene(vecA,vecB)
        print("Valor-p: {:}".format(resLev.pvalue), file=f)
        if (resLev.pvalue < 0.05):
            print("Rejeitou H0 -> variancias diferentes:", file=f)
            eqVar = False
        else:
            print("Falhou em rejeitar H0 -> variancias iguais:", file=f)
            eqVar = True
        print("Teste T diferença entre medias. H0 médias iguais:", file=f)
        TtestResult = stats.ttest_ind(vecA,vecB, equal_var=eqVar)
        ci = TtestResult.confidence_interval()
        print("Valor-p: {:}".format(TtestResult.pvalue), file=f)
        diff_mean = np.mean(vecA) -np.mean(vecB)
        print("Diferença entre as médias: {:}".format(diff_mean), file=f)
        print("Intervalo 95%: {:} a {:}".format(ci.low,ci.high), file=f)
        if (TtestResult.pvalue < 0.05):
            print("Rejeitou H0 -> medias diferentes.", file=f)
        else:
            print("Falhou em rejeitar H0 -> medias iguais.", file=f)
        return diff_mean, ci.low, ci.high, TtestResult.pvalue
# -----------------------------------------------------------------------------
def anovaResult(lstMedidas,tagLabel,mfileName):
    tagsComp = []
    limitsComp = []
    nVSn = []
    anova = f_oneway(*lstMedidas)
    result = tukey_hsd(*lstMedidas)
    conf = result.confidence_interval(confidence_level=.95)
    for ((i, j), l) in np.ndenumerate(conf.low):
        # filter out self comparisons
        if (i != j) and (j> i):
            h = conf.high[i,j]
            tagsComp.append("{:} vs. \n {:}".format(tagLabel[i],tagLabel[j]))
            limitsComp.append([l,h])
            nVSn.append(l*h)  
    valorp = anova.pvalue    
    with open(mfileName, "w") as f:
        print("Resultado Anova", file=f)
        print("Valor-p: {:}".format(anova.pvalue), file=f)
        print("Estatistica: {:}".format(anova.statistic), file=f)
        if (anova.pvalue < 0.05):
            print("Rejeita H0: pelo menos uma média é diferente",file=f)
        else:
            print("Falha em rejeitar H0: sem evidência para afirmar que uma média é diferente",file=f)
        for i in range(0,len(tagsComp)):
            print("{:}: low: {:.2f}; high: {:.2f}".format(tagsComp[i],limitsComp[i][0],limitsComp[i][1]),file=f)
    return tagsComp, limitsComp,  nVSn, valorp 
# =============================================================================

PPF = os.path.basename(__file__).split("_")[0] + '_'
embeding_dir = './Embedding'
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


def plot_fdps_and_vertical_line(x_sup, y_SO, y_DO, thr, result_df, fig_file_name,fTitle,nbins=80,alfa=0.05):
    
    # Definindo cores acessíveis para daltônicos (ex: azul e laranja)
    # Você pode explorar outras paletas de cores amigáveis para daltônicos no Matplotlib
    # como 'viridis', 'plasma', 'inferno', 'magma' ou 'cividis'. [6, 10]
    addThr = np.log((1-alfa)/alfa)
    # color_so = '#1f77b4'  # Azul
    # color_do = '#ff7f0e'  # Laranja
    Xss = result_df[result_df['L1'] == result_df['L2']]['LLR']
    Xds = result_df[result_df['L1'] != result_df['L2']]['LLR']
    ss = [i[0] for i in Xss] 
    ds = [i[0] for i in Xds]
    xmin, xmax = min(ds)-0.01, max(ss)+0.01
    # width = (xmax-xmin)/(nbins*1.1)
    srange = (xmin,xmax) # scores mínimo e máximo pra considerar nos gráficos
    x = np.linspace(srange[0],srange[1],num=nbins,endpoint=True)
    ss_hist, bins = np.histogram(ss,bins=nbins, range=srange,density=True)
    ds_hist, bins = np.histogram(ds,bins=nbins, range=srange,density=True)
    print(f"{fTitle}")
    print(f"médias: ss {np.mean(ss):.1f}; ds {np.mean(ds):.1f}")
    print(f"desvio: ss {np.std(ss):.1f}; ds {np.std(ds):.1f}")
    
    nTP = np.sum(ss >= (thr+addThr))
    nFN = np.sum(ss <= (thr-addThr))
    nPI  = np.sum( (ss > (thr-addThr)) & (ss < (thr+addThr)) )
    nSS = len(ss)
    nTN = np.sum(ds <= (thr-addThr))
    nFP = np.sum(ds >= (thr+addThr))
    nNI  = np.sum( (ds > (thr-addThr)) & (ds < (thr+addThr)) )
    nDS = len(ds)
    
    TPR = 100*nTP/nSS
    FPR = 100*nFP/nDS
    TNR = 100*nTN/nDS
    FNR = 100*nFN/nSS
    IPR = 100*nPI/nSS
    INR = 100*nNI/nDS
    pSS = 100*nSS/(nSS + nDS)
    pDS = 100*nDS/(nSS + nDS)
    ACC = 100*(nTP + nTN)/(nSS + nDS)
    ACC = (TPR + TNR)/2
    LIN = 100*(nNI + nPI)/(nSS + nDS)
    
    linhas_com_newline = [
                             f"\t\t{fTitle} - previsto\t\t\t\tprecisão\n",
                             "\t\tmesmo locutor\tlocutor diferente\tintervalo\ttotal\n",
                             f"condição\tmesmo locutor\t{nTP} ({TPR:.1f}%)\t {nFN} ({FNR:.1f}%)\t{nPI} ({IPR:.1f}%)\t{nSS} ({pSS:.1f}%)\t\n".replace(".",","),
                             f"\tlocutor diferente\t{nFP} ({FPR:.1f}%)\t{nTN} ({TNR:.1f}%)\t{nNI} ({INR:.1f}%)\t{nDS} ({pDS:.1f}%)\t\n".replace(".",","),
                             f"total\t\t{nTP+nFP}\t{nTN+nFN}\t{nPI+ nNI} ({LIN:.1f}%)\t{nSS + nDS}\t{nTP + nTN} ({ACC:.1f}%)\n".replace(".",","),
                             # f"precisão\t\t\t\t\t{nTP + nTN} ({ACC:.1f}%)".replace(".",","),
                         ]
    
    txtFile = '.'.join(fig_file_name.split('.')[:-1]) + '.txt'
    with open(txtFile, mode='w', encoding='utf-8') as arquivo:
        arquivo.writelines(linhas_com_newline)
    
    fig = plt.figure(figsize=(10, 5))
    # Plotar as FDPs
    plt.plot(x_sup, y_SO, label='Mesmos locutores no CFPB', color='#4477AA', linewidth=2)
    plt.plot(x_sup, y_DO, label='Locutores diferentes no CFPB', color='#ff7f0e', linewidth=2)
    plt.bar(x,ss_hist, width=0.6*(xmax-xmin)/len(x), alpha=0.4, linewidth=.5, color = '#66CCEE', edgecolor='#66CCEE', label="Mesmos locutores no CEFALA1")
    plt.bar(x,ds_hist, width=0.6*(xmax-xmin)/len(x), alpha=0.4, linewidth=.5, color = '#CCBB44', edgecolor='#CCBB44', label="Locutores diferentes no CEFALA1")

    # Encontrar o valor máximo no eixo Y para a linha vertical
    # A função vlines pode ser usada para plotar linhas verticais especificando ymin e ymax. [1, 4, 5]
    # max_y = max(np.max(y_SO), np.max(y_DO))
    # Plotar a linha vertical
    plt.axvline(x=thr, color='#EE6677', linestyle='--', label=f'Limiar (thr={thr:+.2f})')
    plt.axvline(x=addThr, alpha=0.5, color='#EE6677', linestyle='--', label=f'Limiar (thr={thr+addThr:+.2f})')
    plt.axvline(x=-addThr, alpha=0.5, color='#EE6677', linestyle='--', label=f'Limiar (thr={thr-addThr:+.2f})')
    plt.xlim([-20,+20])
    plt.ylim([0.00,0.35])
    # Adicionar rótulos e título
    plt.xlabel('logaritmo da razão de verossimilhanca - LLR (nepers)')
    plt.ylabel('Densidade de Probabilidade')
    plt.title(fTitle)
    plt.legend(loc='upper left')
    plt.grid(True, linestyle='-.',color='gray', alpha=0.7)
    plt.tight_layout() 
    fig.savefig(fig_file_name,dpi=300)

FIGURE_PATH = "./Figuras/"

result_files = [('NAT_PCM_x_NAT_PCM_comparison.parquet','Comparação entre vozes naturais'),
                ('NAT_PCM_x_COQ_PCM_comparison.parquet','Comparação entre voz natural e sintetizada pelo coqui-TTS'),
                ('NAT_PCM_x_EEL_PCM_comparison.parquet','Comparação entre voz natural e sintetizada pelo ElevenLabs'),
                ('NAT_OPS_x_NAT_OPS_comparison.parquet','Comparação entre vozes naturais codificadas por OPUS'),
                ('NAT_OPS_x_COQ_OPS_comparison.parquet','Comparação entre voz natural e sintetizada pelo coqui-TTS codificadas por OPUS'),
                ('NAT_OPS_x_EEL_OPS_comparison.parquet','Comparação entre voz natural e sintetizada pelo ElevenLabs codificadas por OPUS')]
dictLRSS = {}
k = 0
lstValoresMarca = []
lstTagSelMarcas = []
nGender = pd.read_csv('genero_locutores.csv',sep='\t')
tmpMasc = list(nGender[nGender['Genero'] == 0]['Locutor'].copy().reset_index(drop=True))
tmpFemi = list(nGender[nGender['Genero'] == 1]['Locutor'].copy().reset_index(drop=True))
lstGenero = list(nGender['Genero'])

nDuracao = pd.read_csv('duracao_locutores.csv',sep='\t')
lstDuracao = list(nDuracao['Duracao'])

lstMasc = []
lstFemi = []
diffMF = []
vecCLLR = []

mxtDataDuracaoLLR = np.zeros((len(lstDuracao),7))
mxtDataDuracaoLLR[:,0] = lstDuracao
kD = 1
for file_name, fig_title in result_files:
    result_data_frame = pd.read_parquet(os.path.join(embeding_dir,file_name))
    PLOT_FIGURES = False
    Xss = result_data_frame[result_data_frame['L1'] == result_data_frame['L2']]['LLR']
    Xds = result_data_frame[result_data_frame['L1'] != result_data_frame['L2']]['LLR']
    ss = [i[0] for i in Xss] 
    ds = [i[0] for i in Xds]
    CLLR = cllr(ss,ds)
    vecCLLR.append(CLLR)
    if (PLOT_FIGURES):
        figure_file_name = os.path.join(FIGURE_PATH,'{:02d}_{}'.format(k,file_name.replace("parquet","png")))
        plot_fdps_and_vertical_line(x_sup, y_SO, y_DO, thr, result_data_frame,figure_file_name,fig_title,nbins=80)
    nLoc = list(result_data_frame[result_data_frame['L1'] == result_data_frame['L2']]['L1'].copy().reset_index(drop=True))
    Xss = result_data_frame[result_data_frame['L1'] == result_data_frame['L2']]['LLR'].copy().reset_index(drop=True)
    
    tmpSS = [i[0] for i in Xss] 
    lstMasc.append([i[0] for i,G in zip(Xss,lstGenero) if G == 0] )
    lstFemi.append([i[0] for i,G in zip(Xss,lstGenero) if G == 1] )
    
    mxtDataDuracaoLLR[:,kD] = tmpSS
    kD += 1
    # CLLR, LR_SO, LR_DO = cllr(x,sample_SO,kde_SO,sample_DO,kde_DO):
    dictLRSS['{:02d}'.format(k)] = tmpSS
    # dictLRSS['{:02d}'.format(k)] = Xss 
    lstValoresMarca.append(tmpSS)
    A2 =  file_name.split("_comparison")[0]
    tmpMarca = "{:}{:}_x_{:}{:}".format(A2[0],A2[4],A2[10],A2[14])
    lstTagSelMarcas.append(tmpMarca)
    
    tmpDiffMF = genDiffMeanTest(lstMasc[k],lstFemi[k],os.path.join(FIGURE_PATH,PPF+f'Teste_t_diferenca_MF_{tmpMarca}.txt'),
                    fig_title )
    diffMF.append(tmpDiffMF)
    k += 1

lstCorr = []
for kD in range(1,7):
   lstCorr.append(np.corrcoef(mxtDataDuracaoLLR[:,0], mxtDataDuracaoLLR[:,kD])[0,1])
                
'''
fig = plt.figure(figsize=(10, 5))
for kD in range(1,7):
    plt.scatter(mxtDataDuracaoLLR[:,0], mxtDataDuracaoLLR[:,kD], label=result_files[kD-1][1].split("entre ")[-1], marker='s')
plt.xlabel('Tempo para síntese (s)')
plt.ylabel('LLR (np)')
# plt.title(fTitle)
plt.legend(loc='lower right',fontsize=8)
plt.grid(True, linestyle='-.',color='gray', alpha=0.7)
figure_file_name = os.path.join(FIGURE_PATH,PPF+'LLR_tempo_mesmo_locutor_00.png')
plt.savefig(figure_file_name,dpi=300,bbox_inches='tight')  
  '''
  
diffMF_df = pd.DataFrame(diffMF,columns=['Diferença entre médias','intervalo de confiança','','valor-p'])
diffMF_df.to_csv("diffMF.csv",sep='\t',index=False)
tagsComp, limitsComp, nVSn, _ = anovaResult(lstValoresMarca,lstTagSelMarcas,
                                            PPF+'Anova_LR.txt')
meanPeca = [0.5*(limitsC[1] + limitsC[0]) for limitsC in limitsComp]
limitsAnova = np.array([ [m-lim[0],lim[1]-m] for lim, m in zip(limitsComp,meanPeca)] )

fig, ax1 = plt.subplots(nrows=1, ncols=2,figsize =(16, 6))
ax1[0] = pirateplot(lstValoresMarca,lstTagSelMarcas,ax1[0],tckAngle=45,Paleta='viridis')
ax1[0].set_title("Valores, medidas descritivas e inferenciais \n do LLR entre mesmo locutor")
ax1[0].set_ylabel('LLR entre mesmo locutor (nepers)')
ax1[0].set_xlabel('Comparação')

ax1[1].errorbar(meanPeca,range(0,len(meanPeca)),xerr=limitsAnova.T,
             linestyle=' ',marker='s', capsize=4, color='#4477AA')
ax1[1].plot([0,0],[-0.5,len(meanPeca)-0.5], linestyle='-.',linewidth=2, color='black')
ax1[1].set_yticks(range(0,len(meanPeca)),tagsComp)
ax1[1].set_title("Comparação dos valores de \n LLR entre mesmo locutor")
plt.grid(color='gray', linestyle='-.', linewidth=0.5)
ax1[1].set_xlabel('Diferença de LLR (nepers)')
ax1[1].set_ylim([-0.5,len(meanPeca)-0.5])
figure_file_name = os.path.join(FIGURE_PATH,PPF+'RDI_ANOVA_00.png')
plt.savefig(figure_file_name,dpi=300,bbox_inches='tight')  

fig, ax1 = plt.subplots(nrows=1, ncols=2,figsize =(16, 6), sharey=True)
# fig.subplots_adjust(hspace=0)
fig.subplots_adjust(wspace=0)
ax1[0] = pirateplot(lstFemi,lstTagSelMarcas,ax1[0],tckAngle=45,Paleta='viridis')
ax1[0].set_title("Valores, medidas descritivas e inferenciais \n do LLR entre mesmo locutor feminino")
ax1[0].set_ylabel('LLR entre mesmo locutor (nepers)')
ax1[0].set_xlabel('Comparação')

ax1[1] = pirateplot(lstMasc,lstTagSelMarcas,ax1[1],tckAngle=45,Paleta='viridis')
ax1[1].set_title("Valores, medidas descritivas e inferenciais \n do LLR entre mesmo locutor masculino")
ax1[1].set_xlabel('Comparação')
# ax1[1].set_yticklabels([])

figure_file_name = os.path.join(FIGURE_PATH,PPF+'RDI_LLR_por_genero_00.png')
plt.savefig(figure_file_name,dpi=300,bbox_inches='tight')  


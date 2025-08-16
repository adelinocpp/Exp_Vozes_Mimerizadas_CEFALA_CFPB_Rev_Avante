'''

Rodar no sb_env
'''

import os
import re
import numpy as np
import soundfile as sf
import pandas as pd
import warnings
from typing import List, Tuple
from utils import list_contend
import wave
# Configuração para suprimir warnings
warnings.filterwarnings("ignore")

def get_audio_duration(wav_file_path):
    with wave.open(wav_file_path, 'rb') as wav_file:
        frames = wav_file.getnframes()
        rate = wav_file.getframerate()
        duration = frames / float(rate)
    return duration

class TextGridProcessor:
    @staticmethod
    def read_textgrid(filename: str) -> list:
        """Lê um arquivo TextGrid e retorna suas linhas"""
        try:
            with open(filename, 'r', encoding='utf-8') as fid:
                return fid.readlines()
        except UnicodeDecodeError:
            with open(filename, 'r', encoding='latin-1') as fid:
                return fid.readlines()
    
    @staticmethod
    def textgrid_to_interval_matrix(filename: str, tier_value: str) -> List[Tuple[float, float, int]]:
        """
        Extrai intervalos de um tier específico de um arquivo TextGrid
        
        Args:
            filename: Caminho para o arquivo TextGrid
            tier_value: Nome do tier a ser extraído
            
        Returns:
            Lista de tuplas (xmin, xmax, valor)
        """
        lines = TextGridProcessor.read_textgrid(filename)
        if not lines:
            return []
        
        # Encontra o número de intervalos
        n_intervals = None
        for line in lines:
            if 'intervals: size' in line:
                n_intervals = int(line.split('=')[1].strip())
                break
        
        if n_intervals is None:
            return []
        
        # Encontra intervalos válidos
        seg_mtx = []
        current_line = 0
        
        # Procura pelo início dos intervalos
        while current_line < len(lines) and 'intervals [' not in lines[current_line]:
            current_line += 1
        
        # Processa cada intervalo
        for _ in range(n_intervals):
            current_line += 1  # Pula o cabeçalho do intervalo
            
            # Extrai xmin
            if current_line >= len(lines): break
            xmin_line = lines[current_line].strip()
            if not xmin_line.startswith('xmin'): 
                current_line += 1
                continue
            xmin = float(xmin_line.split('=')[1].strip())
            
            # Extrai xmax
            current_line += 1
            if current_line >= len(lines): break
            xmax_line = lines[current_line].strip()
            if not xmax_line.startswith('xmax'): 
                current_line += 1
                continue
            xmax = float(xmax_line.split('=')[1].strip())
            
            # Extrai texto
            current_line += 1
            if current_line >= len(lines): break
            text_line = lines[current_line].strip()
            if not text_line.startswith('text'): 
                current_line += 1
                continue
            
            # Processa valor do texto
            
            svalue = text_line.split('=')[1].strip().strip('"')
            tvalue = svalue
            
            seg_mtx.append((xmin, xmax, tvalue))
            current_line += 1
        
        return seg_mtx

    @staticmethod
    def textgrid_to_vector(
        filename: str, 
        fs: int, 
        step: float = None, 
        win: float = None, 
        continuous: bool = False, 
        border: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Converte TextGrid em vetores temporais
        
        Args:
            filename: Caminho para o arquivo TextGrid
            fs: Taxa de amostragem do áudio
            step: Passo de tempo (s)
            win: Tamanho da janela (s)
            continuous: Modo contínuo
            border: Tamanho da borda para ponderação
            
        Returns:
            Tupla (vF, T, vP) - vetor de valores, vetor de tempo, vetor de pesos
        """
        # Valores padrão
        if step is None:
            step = 1 / fs
        if win is None:
            win = step
        
        # Passo 1: Obter matriz de intervalos
        seg_mtx = []
        try:
            lines = TextGridProcessor.read_textgrid(filename)
            n_intervals = int(lines[13].split('=')[1].strip())
            
            for i in range(n_intervals):
                start_line = 15 + i * 4
                if start_line + 2 >= len(lines):
                    break
                
                xmin = float(lines[start_line].split('=')[1].strip())
                xmax = float(lines[start_line+1].split('=')[1].strip())
                text = lines[start_line+2].split('=')[1].strip().strip('"')
                
                try:
                    tvalue = int(text) if text else 0
                except ValueError:
                    tvalue = 1 if text else 0
                
                seg_mtx.append((xmin, xmax, tvalue))
        except Exception as e:
            print(f"Erro ao processar TextGrid: {str(e)}")
            return np.array([]), np.array([]), np.array([])
        
        if not seg_mtx:
            return np.array([]), np.array([]), np.array([])
        
        # Encontra o tempo máximo
        xmax = max(interval[1] for interval in seg_mtx)
        seg_mtx = sorted(seg_mtx, key=lambda x: x[0])
        n_rows = len(seg_mtx)
        
        # Modo discreto
        if not continuous:
            T = np.arange(win / 2, xmax - win / 2 + step, step)
            vP = np.ones(len(T))
            vF = np.zeros(len(T))
            
            current_interval = 0
            for i, t in enumerate(T):
                # Avança para o intervalo atual
                while (current_interval < n_rows and 
                       seg_mtx[current_interval][1] < t):
                    current_interval += 1
                
                # Verifica se está dentro do intervalo
                if (current_interval < n_rows and 
                    seg_mtx[current_interval][0] <= t < seg_mtx[current_interval][1]):
                    vF[i] = seg_mtx[current_interval][2]
            
            # Processamento de bordas (simplificado)
            if border > 1:
                # Implementação básica - ajuste conforme necessário
                transitions = np.where(np.diff(vF) != 0)[0] + 1
                for idx in transitions:
                    start = max(0, idx - border)
                    end = min(len(vF), idx + border)
                    vP[start:end] = np.linspace(0.5, 1, end - start)
            
            return vF, T, vP
        
        # Modo contínuo
        else:
            # Cria vetor por amostra
            T_sample = np.arange(0, xmax, 1/fs)
            vF_sample = np.zeros(len(T_sample))
            vP_sample = np.ones(len(T_sample))
            
            current_interval = 0
            for i, t in enumerate(T_sample):
                while (current_interval < n_rows and 
                       seg_mtx[current_interval][1] < t):
                    current_interval += 1
                
                if (current_interval < n_rows and 
                    seg_mtx[current_interval][0] <= t < seg_mtx[current_interval][1]):
                    vF_sample[i] = seg_mtx[current_interval][2]
            
            # Agrega por janelas
            n_win = int(win * fs)
            n_step = int(step * fs)
            n_frames = (len(vF_sample) - n_win) // n_step + 1
            
            vF = np.zeros(n_frames)
            T = np.zeros(n_frames)
            vP = np.ones(n_frames)
            
            for i in range(n_frames):
                start = i * n_step
                end = start + n_win
                vF[i] = np.mean(vF_sample[start:end])
                T[i] = T_sample[start] + win / 2
            
            return vF, T, vP

class AudioSegmenter:
    @staticmethod
    def segment_audio_files(input_dir: str, output_dir: str):
        """
        Segmenta arquivos de áudio baseado em anotações TextGrid
        
        Args:
            input_dir: Diretório com arquivos .wav e .TextGrid
        """
        # Lista arquivos TextGrid
        all_files = os.listdir(input_dir)
        # textgrid_files = [f for f in all_files if f.lower().endswith('.textgrid')]
        audio_files = [f for f in all_files if f.lower().endswith('.wav')]
        audio_files.sort()
        # base_names = [os.path.splitext(f)[0] for f in textgrid_files]
        
        print(f"Encontrados {len(audio_files)} arquivos para processamento")
        
        # Processa cada arquivo
        for i, audio_file in enumerate(audio_files):
            # audio_file = os.path.join(input_dir, f"{base_name}.wav")
            base_name = os.path.splitext(audio_file)[0].split("_M3")[0]
            textgrid_file = os.path.join(input_dir, f"{base_name}_SEG22.TextGrid")
            
            print(f"\nProcessando: {base_name}")
            
            # Carrega áudio
            try:
                y, fs = sf.read( os.path.join(input_dir,audio_file))
            except Exception as e:
                print(f"Erro ao carregar áudio: {str(e)}")
                continue
            
            # Processa cada tipo de segmento
            segments = [
                ('FALAESP', '_01.wav'),
                ('TEXTO', '_02.wav'),
                ('FRASES', '_03.wav')
            ]
            
            for tier_name, suffix in segments:
                output_file = os.path.join(output_dir, f"{base_name}{suffix}")
                
                # Obtém intervalos do TextGrid
                intervals = TextGridProcessor.textgrid_to_interval_matrix(textgrid_file, tier_name)
                if not intervals:
                    print(f"  Tier '{tier_name}' não encontrado ou vazio")
                    continue
                
                # Concatena segmentos de áudio
                y_temp = np.array([], dtype=y.dtype)
                for start, end, value in intervals:
                    if  bool(re.match(r'^F\d{2}', value)) and (tier_name == "FRASES"):
                        start_sample = int(start * fs)
                        end_sample = int(end * fs)
                        if start_sample < len(y) and end_sample <= len(y):
                            y_temp = np.concatenate((y_temp, y[start_sample:end_sample]))
                    else:
                        if (value == tier_name):
                            start_sample = int(start * fs)
                            end_sample = int(end * fs)
                            if start_sample < len(y) and end_sample <= len(y):
                                y_temp = np.concatenate((y_temp, y[start_sample:end_sample]))
                
                # Salva resultado
                try:
                    sf.write(output_file, y_temp, fs)
                    print(f"  Segmento '{tier_name}' salvo: {os.path.basename(output_file)}")
                except Exception as e:
                    print(f"  Erro ao salvar segmento: {str(e)}")

if __name__ == "__main__":
    # Configurações
    INPUT_DIR = "./CEFALA1_audios_M3"
    OUTPUT_DIR = "./CEFALA1_Separados"
    # Garante que o diretório existe
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # Executa o processamento
    audio_file_list = list_contend(INPUT_DIR,(".wav",))
    padrao_Gender = r"\d{4}([A-Z])_"
    padrao_Num = r"_(\d{4})"
    lstGender = []
    for file_name in audio_file_list:
        match1 = re.search(padrao_Gender, file_name.split(os.sep)[-1])
        match2 = re.search(padrao_Num, file_name.split(os.sep)[-1])
        if (match1.group(1) == 'M'):
            lstGender.append([match2.group(1),0])
        else:
            lstGender.append([match2.group(1),1])
    df_Gender = pd.DataFrame(lstGender, columns=['Locutor','Genero'])
    df_Gender.to_csv('genero_locutores.csv',sep='\t',index=False)
    
    lstDuration = []
    wav_speaker_list = list_contend("./CEFALA1_Separados",("_01.wav",))
    for speaker_wav_path in wav_speaker_list:
        duration = get_audio_duration(speaker_wav_path)
        match2 = re.search(padrao_Num, speaker_wav_path.split(os.sep)[-1])
        lstDuration.append([match2.group(1), duration])
        
    df_Duration = pd.DataFrame(lstDuration, columns=['Locutor','Duracao'])
    df_Duration.to_csv('duracao_locutores.csv',sep='\t',index=False)    
    EXECUTE_SAMPLE = False
    if (EXECUTE_SAMPLE):
        print("Iniciando segmentação de áudios...")
        AudioSegmenter.segment_audio_files(INPUT_DIR, OUTPUT_DIR)
        print("\nProcessamento concluído!")
    else:
        print("Segmentação de áudios não executada.")

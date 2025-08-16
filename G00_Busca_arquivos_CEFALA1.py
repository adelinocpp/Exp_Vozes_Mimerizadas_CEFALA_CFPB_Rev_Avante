import os
import re
import sys
import subprocess
import warnings
import librosa
import soundfile as sf
import shutil

# Configuração para suprimir warnings
warnings.filterwarnings("ignore", category=UserWarning, module="librosa")

# Verifica e instala dependências necessárias
try:
    import librosa
    import soundfile as sf
except ImportError:
    print("Instalando dependências necessárias...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "librosa", "soundfile", "resampy"])
    import librosa
    import soundfile as sf

# Função para reamostrar áudio para 24 kHz (coqui-TTS)
def reamostrar_audio(caminho_entrada, caminho_saida, sr_destino=24000):
    try:
        # Carrega o áudio convertendo para mono
        y, sr_original = librosa.load(caminho_entrada, sr=None, mono=True)
        
        # Verifica se já está na taxa desejada
        if sr_original == sr_destino:
            sf.write(caminho_saida, y, sr_destino, subtype='PCM_16')
            return True
        
        # Reamostra para 24 kHz (coqui-TTS)
        y_resampled = librosa.resample(
            y, 
            orig_sr=sr_original, 
            target_sr=sr_destino, 
            res_type='kaiser_best'
        )
        
        # Salva o arquivo reamostrado
        sf.write(caminho_saida, y_resampled, sr_destino, subtype='PCM_16')
        return True
        
    except Exception as e:
        print(f"  ERRO no processamento: {str(e)}")
        return False

# Configurações principais
origem = "/media/adelino/WINTERFELL/BackUps_DOUTORADO/00_Bases_de_Dados_Repositorio/00_CorpusCEFALA1/03_CorpusCEFALA1_Audio"
destino = "./CEFALA1_audios_M3"
padrao_nome = re.compile(r'^([^_]+_\d{4}[MF])_M3_[^_]+\.wav$', re.IGNORECASE)

# Cria diretório de destino se não existir
os.makedirs(destino, exist_ok=True)

# Contadores
total_encontrados = 0
sucesso_audio = 0
sucesso_textgrid = 0
falhas = 0

print("Iniciando processamento de áudios...")
print(f"Origem: {origem}")
print(f"Destino: {destino}\n")

# Percorre recursivamente o diretório
for raiz, _, arquivos in os.walk(origem):
    for arquivo in arquivos:
        if arquivo.lower().endswith('.wav'):
            match = padrao_nome.match(arquivo)
            if match:
                prefixo_locutor = match.group(1)  # Ex: "Locutor_0001M"
                num_locutor = prefixo_locutor.split('_')[1][:4]
                
                if not (1 <= int(num_locutor) <= 108):
                    continue
                    
                total_encontrados += 1
                caminho_origem_audio = os.path.join(raiz, arquivo)
                caminho_destino_audio = os.path.join(destino, arquivo)
                
                print(f"Processando áudio: {arquivo}")
                
                # Processa o áudio
                if reamostrar_audio(caminho_origem_audio, caminho_destino_audio):
                    sucesso_audio += 1
                    print("  ✓ Áudio reamostrado para 24kHz")
                else:
                    falhas += 1
                    print("  ✕ Falha no processamento do áudio")
                
                # Processa o TextGrid correspondente
                nome_textgrid = prefixo_locutor + "_SEG22.TextGrid"
                caminho_origem_textgrid = os.path.join(raiz, nome_textgrid)
                
                if os.path.exists(caminho_origem_textgrid):
                    caminho_destino_textgrid = os.path.join(destino, nome_textgrid)
                    shutil.copy2(caminho_origem_textgrid, caminho_destino_textgrid)
                    sucesso_textgrid += 1
                    print(f"  ✓ TextGrid copiado: {nome_textgrid}")
                else:
                    print(f"  ! TextGrid não encontrado: {nome_textgrid}")

# Relatório final
print("\n" + "="*50)
print("Resumo do processamento:")
print(f"Arquivos de áudio encontrados: {total_encontrados}")
print(f"Áudios processados com sucesso: {sucesso_audio}")
print(f"Arquivos TextGrid copiados: {sucesso_textgrid}")
print(f"Falhas no processamento: {falhas}")
print("="*50)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 06:59:09 2025

@author: adelino
"""
from utils import list_contend
import subprocess
import os
import tempfile

# -----------------------------------------------------------------------------
def emular_perda_qualidade_audio_opus_tools(input_wav_path, output_wav_path, opus_bitrate="32"):
    """
    Emula a perda de qualidade de áudio convertendo um arquivo WAV para Opus
    e depois de volta para WAV, usando as ferramentas de linha de comando opusenc e opusdec.

    Args:
        input_wav_path (str): Caminho para o arquivo WAV de entrada.
        output_wav_path (str): Caminho para o arquivo WAV de saída.
        opus_bitrate (str): Taxa de bits para a codificação Opus em kbit/s (ex: "32", "64").
                            Taxas de bits menores resultam em mais perda de qualidade.
    """
    # Criar um arquivo temporário para o Opus
    temp_opus_file = None
    try:
        # Usar tempfile para garantir nomes de arquivos temporários únicos e seguros
        with tempfile.NamedTemporaryFile(suffix=".opus", delete=False) as tmp:
            temp_opus_file = tmp.name

        print(f"Carregando arquivo: {input_wav_path}")

        # 1. Codificar WAV para Opus usando opusenc
        # opusenc [options] input_file output.opus
        # --bitrate N: Set target bitrate in kbit/s (6–256 per channel) [1, 5, 6, 7, 8]
        opusenc_command = [
            "opusenc",
            "--bitrate", opus_bitrate,
            input_wav_path,
            temp_opus_file
        ]
        print(f"Executando comando opusenc: {' '.join(opusenc_command)}")
        subprocess.run(opusenc_command, capture_output=False, text=False, check=True)
        # result_enc = subprocess.run(opusenc_command, capture_output=True, text=True, check=True)
        # print("Saída opusenc (stdout):", result_enc.stdout)
        # if result_enc.stderr:
        #     print("Saída opusenc (stderr):", result_enc.stderr)

        # 2. Decodificar Opus para WAV usando opusdec
        # opusdec [options] input.opus [output.wav] [3, 4, 9]
        opusdec_command = [
            "opusdec",
            temp_opus_file,
            output_wav_path
        ]
        print(f"Executando comando opusdec: {' '.join(opusdec_command)}")
        subprocess.run(opusdec_command, capture_output=False, text=False, check=True)
        # result_dec = subprocess.run(opusdec_command, capture_output=True, text=True, check=True)
        # print("Saída opusdec (stdout):", result_dec.stdout)
        # if result_dec.stderr:
        #     print("Saída opusdec (stderr):", result_dec.stderr)

        print(f"Processo concluído. Arquivo de saída salvo em: {output_wav_path}")

    except FileNotFoundError:
        print("Erro: As ferramentas 'opusenc' ou 'opusdec' não foram encontradas.")
        print("Certifique-se de que o pacote 'opus-tools' está instalado e acessível no seu PATH.")
        print("Para Ubuntu/Debian: sudo apt-get install opus-tools")
        print("Para Windows: Baixe de https://opus-codec.org/downloads/ e adicione ao PATH, ou use Chocolatey." )
    except subprocess.CalledProcessError as e:
        print(f"Erro ao executar comando externo: {e}")
        print(f"Comando falhou: {e.cmd}")
        print(f"Stdout: {e.stdout}")
        print(f"Stderr: {e.stderr}")
    except Exception as e:
        print(f"Ocorreu um erro inesperado: {e}")
    finally:
        # Limpar o arquivo temporário
        if temp_opus_file and os.path.exists(temp_opus_file):
            os.remove(temp_opus_file)
            print(f"Arquivo temporário {temp_opus_file} removido.")
# -----------------------------------------------------------------------------

lst_path_source = [('CEFALA1_Separados',  'CEFALA1_Separados_opus'),
                   ('CEFALA1_coqui_tts',  'CEFALA1_coqui_tts_opus' ),
                   ('CEFALA1_elevenlabs', 'CEFALA1_elevenlabs_opus' )]

lst_path_source = [('CEFALA1_elevenlabs', 'CEFALA1_elevenlabs_opus' )]
for in_path, out_path in lst_path_source:
    wav_speaker_list = list_contend(in_path,(".wav",))
    for speaker_wav_path in wav_speaker_list:
        base_file_name = speaker_wav_path.split(os.sep)[-1]
        out_file_name = os.path.join(out_path,base_file_name)
        emular_perda_qualidade_audio_opus_tools(speaker_wav_path, out_file_name, opus_bitrate="32k")
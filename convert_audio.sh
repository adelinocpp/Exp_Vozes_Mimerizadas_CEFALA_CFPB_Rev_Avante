#!/bin/bash

# Define os diretórios de entrada e saída
INPUT_DIR="CEFALA1_elevenlabs_mp3"
OUTPUT_DIR="CEFALA1_elevenlabs"

# Cria o diretório de saída se ele não existir
mkdir -p "$OUTPUT_DIR"

# Loop através de cada arquivo .wav no diretório de entrada
for x in "$INPUT_DIR"/*.wav; do
    # Extrai apenas o nome do arquivo (sem o caminho do diretório)
    filename=$(basename "$x")

    # Constrói o caminho completo para o arquivo de saída
    # O "${filename%.*}" remove a extensão do arquivo
    output_path="$OUTPUT_DIR/${filename%.*}.wav" # Adicionado "_converted" para clareza, pode remover se quiser o nome exato

    # Executa o ffmpeg para converter o arquivo
    # -i "$x": arquivo de entrada
    # -acodec pcm_s16le: define o codec de áudio para PCM assinado de 16 bits, little-endian [6, 7, 9]
    # -ar 24000: define a taxa de amostragem para 24000 Hz [7]
    # "$output_path": arquivo de saída
    ffmpeg -i "$x" -acodec pcm_s16le -ar 24000 "$output_path"
done

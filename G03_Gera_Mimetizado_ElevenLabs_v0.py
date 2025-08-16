#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  8 07:36:34 2025

@author: adelino

run over env openvoice
"""
import os
from elevenlabs.client import ElevenLabs
# from elevenlabs import play
from elevenlabs.types import VoiceSettings #, Voice
from utils import list_contend
from dotenv import load_dotenv
# --- Configurações ---
ELEVENLABS_API_KEY = os.getenv('ELEVENLABS_API_KEY')
client = ElevenLabs(api_key=ELEVENLABS_API_KEY)

text_to_synthesize = 'Galileu saiu da igreja e parou na pequena praça, voltando o olhar para a poderosa massa de edificações de Santa Maria Sopra Minerva, a catedral da Inquisição. Ergueu os olhos para as janelas da ala esquerda, onde os inquisidores geralmente se reuniam, onde se faziam os julgamentos e se passavam as sentenças. O sol brilhava no céu radioso; o gigantesco sol em torno do qual, nesse mesmo momento, como durante séculos incalculáveis, girava a Terra, uma minúscula esfera de terra e argila. Uns poucos seres humanos, a milésima parte de um grão de pó, se tinham reunido num ponto diminuto dessa bola minúscula, girando invisíveis no espaço, para proclamar que ela era imóvel. Mas ela continuava sempre a girar com uma velocidade inimaginável, e com ela os pobres seres que a habitavam. Galileu fitou as janelas, e gritou com a alegre imprudência de um menino de rua: "E pur si muove!".'
phrases_to_synthesize = 'Olha lá o avião azul. Minha mãe namorou um anjo. Sônia, sabe sambar sozinha. Érica tomou suco de pêra e amora. Eu precisei de microfone na conferência. Podia dizer as horas, por favor? A fila aumentou, ao longo do dia. A proposta foi inspecionada pela gerência. Minhas correspondências não estão em casa. As queimadas devem diminuir, este ano. De dia apague a luz. O atabaque do Tito é coberto com pele de gato. Procurei Maria na copa. Daqui a pouco a gente irá pousar. Preciso de ir renovar minha habilitação. Você está jóia? Yuri viu um pequeno jabuti xereta e dez cegonhas felizes comendo kiwi. A rápida raposa marrom pulou sobre o cão preguiçoso. Quem rouba é ladrão, quem rouba muito é barão, quem rouba muito mas esconde passa de barão a visconde. Quando se joga o jogo dos tronos, você vence ou você morre.'
output_path = "./CEFALA1_elevenlabs_mp3"
wav_speaker_list = list_contend("./CEFALA1_Separados",("_01.wav",))
for speaker_wav_path in wav_speaker_list:
    # speaker_wav_path = "./CEFALA1_audios_M3/Locutor_0001M_M3_S.wav"
    base_file_name = speaker_wav_path.split(os.sep)[-1].split("_01.")[0]
    out_text = os.path.join(output_path,"{:}_EL_02.wav".format(base_file_name))
    out_phrase = os.path.join(output_path,"{:}_EL_03.wav".format(base_file_name))
    if (os.path.exists(out_text)):
        continue
    print(f"Processando {base_file_name}...")
    with open(speaker_wav_path, "rb") as audio_file:
        cloned_voice = client.voices.ivc.create(
            name=base_file_name,
            files=[audio_file]  # Passa o objeto de arquivo aberto
        )
    cloned_voice_id = cloned_voice.voice_id

    audio_stream = client.text_to_speech.convert(
            text=text_to_synthesize,
            voice_id=cloned_voice_id, # Passa o voice_id diretamente
            voice_settings=VoiceSettings(
                    stability=0.85,
                    similarity_boost=0.95,
                    style=0.0,
                    use_speaker_boost=True
                    ),
            model_id="eleven_multilingual_v2"
        )
    with open(out_text, "wb") as f:
        for chunk in audio_stream:
            if chunk:
                f.write(chunk)
    
    audio_stream = client.text_to_speech.convert(
            text=phrases_to_synthesize,
            voice_id=cloned_voice_id, # Passa o voice_id diretamente
            voice_settings=VoiceSettings(
                        stability=0.85,
                        similarity_boost=0.95,
                        style=0.0,
                        use_speaker_boost=True
                    ), # Passa as configurações separadamente
            model_id="eleven_multilingual_v2"
        )
    with open(out_phrase, "wb") as f:
        for chunk in audio_stream:
            if chunk:
                f.write(chunk)
    
    print(f"Áudio {base_file_name} processado.")


"""Cadastro de voz: grava ~15s → extrai embedding → persiste no banco.

É o ponto de entrada para popular a base de referências (HANDOFF §4.5/§6.5).
"""
from audio import gravar_audio
from embeddings import emb_de_array, emb_de_arquivo
from db import salvar_referencia


def cadastrar_voz(nome, papel, segundos=15, guardar_audio=True):
    """Grava ~15s do microfone, extrai o embedding e persiste no banco.
    guardar_audio=False → salva só o embedding (recomendado p/ PACIENTE; §4.6/§8)."""
    audio = gravar_audio(segundos=segundos)
    emb = emb_de_array(audio)
    return salvar_referencia(nome, papel, emb, audio=audio if guardar_audio else None)


def cadastrar_voz_de_arquivo(nome, papel, audio_path, guardar_audio=True):
    """Cadastra a partir de um .wav já existente (pessoa falando sozinha).
    Útil quando o enrollment foi gravado fora (ex.: a célula de gravação do Colab)."""
    import soundfile as sf
    emb = emb_de_arquivo(audio_path)
    audio = None
    if guardar_audio:
        audio, _ = sf.read(audio_path, dtype="float32")
    return salvar_referencia(nome, papel, emb, audio=audio)

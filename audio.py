"""Gravação de áudio do microfone local (sounddevice).

Grava sempre em 16 kHz mono float32 — o formato que WhisperX e pyannote esperam.

O `sounddevice` é importado preguiçosamente: ele depende da lib de sistema PortAudio
(`libportaudio2`). Mantendo o import dentro da função, este módulo (e quem o importa:
cadastro.py, main.py) continua utilizável sem mic — só `gravar_audio()` exige PortAudio.
"""
import soundfile as sf
import numpy as np
from config import SAMPLE_RATE


def _sd():
    """Importa sounddevice sob demanda, com erro amigável se faltar PortAudio."""
    try:
        import sounddevice as sd
        return sd
    except OSError as e:
        raise OSError(
            "PortAudio não encontrado — necessário para gravar do microfone.\n"
            "Instale a lib de sistema: sudo apt install libportaudio2\n"
            "(alternativa sem mic: grave o .wav por outro meio e use "
            "`cadastrar --arquivo` / `transcrever --audio`.)"
        ) from e


def gravar_audio(segundos=15, nome_arquivo=None, sr=SAMPLE_RATE):
    """Grava do microfone local. Retorna o array (e salva em disco se nome_arquivo)."""
    sd = _sd()
    print(f"🔴 Gravando {segundos}s — fale agora, sozinho(a) e em ambiente silencioso...")
    audio = sd.rec(int(segundos * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    audio = audio.ravel()
    if nome_arquivo:
        sf.write(nome_arquivo, audio, sr)
        print(f"✅ Salvo: {nome_arquivo}")
    return audio

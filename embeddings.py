"""Modelo de embedding de voz (pyannote) + funções de embedding.

O modelo `pyannote/embedding` é carregado UMA vez e cacheado (lição §3.3).
Carregamento é preguiçoso (na 1ª chamada) para que importar este módulo não
dispare download do modelo gated — útil para testar as partes que não usam o modelo.
"""
import os, tempfile
import numpy as np
import soundfile as sf
from collections import defaultdict
from pyannote.core import Segment
from config import HF_TOKEN, DUR_MIN_EMB, SAMPLE_RATE, DEVICE

_inf = None  # cache de módulo (lição §3.3)


def _inference():
    """Carrega (uma vez) o Inference de embedding. Requer modelo gated + HF_TOKEN."""
    global _inf
    if _inf is None:
        import torch
        from pyannote.audio import Model, Inference
        model = Model.from_pretrained("pyannote/embedding", token=HF_TOKEN)
        _inf = Inference(model, window="whole", device=torch.device(DEVICE))
    return _inf


def _cos(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def emb_de_arquivo(path):
    """Embedding de um arquivo inteiro (pessoa falando sozinha)."""
    return np.asarray(_inference()(path)).ravel()


def emb_de_array(audio, sr=SAMPLE_RATE):
    """Embedding de um array de áudio (grava .wav temporário, extrai, apaga)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, np.asarray(audio, dtype=np.float32).ravel(), sr)
        nome = tmp.name
    try:
        return np.asarray(_inference()(nome)).ravel()
    finally:
        os.remove(nome)


def emb_por_falante(path, turnos, dur_min=DUR_MIN_EMB):
    """Centroide de embedding por falante, a partir dos TURNOS re-segmentados.
    IMPORTANTE: usa `turnos`, NUNCA result['segments'] (ver lição §3.1)."""
    inf = _inference()
    acc, dur = defaultdict(list), defaultdict(float)
    for t in turnos:
        spk = t["speaker"]
        d = t["end"] - t["start"]
        dur[spk] += d
        if d < dur_min:
            continue
        try:
            e = inf.crop(path, Segment(t["start"], t["end"]))
            acc[spk].append(np.asarray(e).ravel())
        except Exception:
            pass  # trecho na borda do arquivo, etc.
    cent = {spk: np.mean(v, axis=0) for spk, v in acc.items() if v}
    return cent, dict(dur)

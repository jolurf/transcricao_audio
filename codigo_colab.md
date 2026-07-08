!pip install git+https://github.com/openai/whisper.git -q
!sudo apt update && sudo apt install ffmpeg -y
!pip install ffmpeg
!pip install whisperx -q #novo, qualquer coisa, apagar
!pip install pyannote.audio -q #novo, qualquer coisa, apagar
!pip install pydub nest_asyncio -q
!pip install -q -U "ctranslate2>=4.5.0"
!pip install -q nvidia-cudnn-cu12
!pip uninstall -y numpy scipy scikit-learn
!pip install numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.2

# @title 🎤 Gravar Áudio no Colab
from IPython.display import Javascript
from google.colab import output
from base64 import b64decode
import ffmpeg

# Código JavaScript para acessar o microfone do navegador
RECORD = """
const sleep  = time => new Promise(resolve => setTimeout(resolve, time))
const b2text = blob => new Promise(resolve => {
  const reader = new FileReader()
  reader.onloadend = e => resolve(e.target.result)
  reader.readAsDataURL(blob)
})
var record = time => new Promise(async resolve => {
  stream = await navigator.mediaDevices.getUserMedia({ audio: true })
  recorder = new MediaRecorder(stream)
  chunks = []
  recorder.ondataavailable = e => chunks.push(e.data)
  recorder.start()
  await sleep(time * 1000)
  recorder.onstop = async ()=>{
    blob = new Blob(chunks)
    text = await b2text(blob)
    resolve(text)
  }
  recorder.stop()
})
"""

def gravar_audio(segundos=5, nome_arquivo='audio_gravado.wav'):
  display(Javascript(RECORD))
  print(f"🔴 Gravando por {segundos} segundos...")
  s = output.eval_js('record(%d)' % segundos)
  b = b64decode(s.split(',')[1])

  with open(nome_arquivo, 'wb') as f:
    f.write(b)

  print(f"✅ Gravação concluída! Salvo como: {nome_arquivo}")
  return nome_arquivo

# --- EXECUÇÃO ---
# Edite o número abaixo para mudar o tempo de gravação
print("Comece a falar agora")
arquivo = gravar_audio(segundos=10)
print('Acabou')

import whisperx
import torch
import os

# ===== CONFIG =====
AUDIO_CONSULTA = "teste_duas_vozes_pt.wav"     # áudio da consulta a transcrever
REF_MEDICO     = "embed.wav"   # ~15s do médico falando SOZINHO (enrollment)

HF_TOKEN = #esta no.env
WHISPER_MODEL = "inesc-id/WhisperLv3-X-PT-All"
IDIOMA        = "pt"

# nº de falantes esperados na sala: médico + paciente + até 2 acompanhantes
MIN_SPEAKERS = 2
MAX_SPEAKERS = 4

# limiares de identificação (CALIBRAR nos seus dados — ver última célula)
SIM_MEDICO_MIN = 0.50   # acima disso, um cluster é tratado como médico (une médico dividido)
MARGEM_AMBIGUA = 0.10   # se 2 clusters ficam a < isso da referência, marca ambíguo
DUR_MIN_EMB    = 1.0    # ignora segmentos < 1s ao montar o embedding (ruidosos)

# identificar o paciente TAMBÉM por enrollment? (mais confiável que a heurística)
ENROLL_PACIENTE = False
REF_PACIENTE    = "ref_paciente.wav"

device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "int8" if device == "cuda" else "int8"



import whisperx, torch
from whisperx.diarize import DiarizationPipeline
from google.colab import userdata


model = whisperx.load_model(WHISPER_MODEL, device=device,
                                    compute_type=compute_type, language=IDIOMA, task="transcribe")
model_a, metadata = whisperx.load_align_model(language_code=IDIOMA, device=device)
diarize_model = DiarizationPipeline(token=HF_TOKEN, device=device)
print("modelos carregados")
result = model.transcribe(audio, batch_size=2)    # <- vai gerar VÁRIOS segmentos
result = whisperx.align(result["segments"], model_a, metadata, audio, device,
                        return_char_alignments=False)
diarize_segments = diarize_model(audio, min_speakers=MIN_SPEAKERS, max_speakers=MAX_SPEAKERS)
result = whisperx.assign_word_speakers(diarize_segments, result)
# Re-segmenta por falante a partir das PALAVRAS (não confia na segmentação do Whisper)

def resegmentar_por_falante(result, gap_max=1.0):
    palavras = []
    for seg in result["segments"]:
        for w in seg.get("words", []):
            if "start" in w and "speaker" in w:
                palavras.append(w)
    palavras.sort(key=lambda w: w["start"])

    turnos, atual = [], None
    for w in palavras:
        novo = (atual is None
                or w["speaker"] != atual["speaker"]
                or w["start"] - atual["end"] > gap_max)
        if novo:
            atual = {"speaker": w["speaker"], "start": w["start"],
                     "end": w["end"], "text": w["word"]}
            turnos.append(atual)
        else:
            atual["end"] = w["end"]
            atual["text"] += " " + w["word"]
    return turnos

turnos = resegmentar_por_falante(result)
print("nº de turnos:", len(turnos))
for t in turnos:
    print(f"[{t['speaker']} {t['start']:.1f}-{t['end']:.1f}] {t['text']}")


# ===== 3. EMBEDDINGS DE VOZ POR FALANTE =====
import numpy as np
from collections import defaultdict
from pyannote.audio import Model, Inference
from pyannote.core import Segment

_emb = Model.from_pretrained("pyannote/embedding", token=HF_TOKEN)
_inf = Inference(_emb, window="whole")

def _cos(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def emb_ref(path):
    """Embedding de uma amostra de referência (pessoa falando sozinha)."""
    return np.asarray(_inf(path)).ravel()

def emb_por_falante(path, turnos, dur_min=DUR_MIN_EMB):
    """Centroide de embedding por falante, a partir dos TURNOS re-segmentados."""
    acc, dur = defaultdict(list), defaultdict(float)
    for t in turnos:
        spk = t["speaker"]
        d = t["end"] - t["start"]
        dur[spk] += d
        if d < dur_min:
            continue
        try:
            e = _inf.crop(path, Segment(t["start"], t["end"]))
            acc[spk].append(np.asarray(e).ravel())
        except Exception:
            pass
    cent = {spk: np.mean(v, axis=0) for spk, v in acc.items() if v}
    return cent, dict(dur)

centroides, tempo_fala = emb_por_falante(AUDIO_CONSULTA, turnos)   # <- passa `turnos`, não `result`

ref_m = emb_ref(REF_MEDICO)
sim_medico = {spk: _cos(ref_m, c) for spk, c in centroides.items()}

print("Similaridade de cada falante com a referência do médico:")
for spk, s in sorted(sim_medico.items(), key=lambda x: -x[1]):
    print(f"  {spk}: {s:.3f}   (fala {tempo_fala.get(spk, 0):.1f}s)")

# ===== 4. MAPEAMENTO DE PAPÉIS =====
# Médico: o mais parecido com a referência + qualquer cluster acima do limiar
# (cobre o caso de o médico ter sido dividido em 2 clusters pela diarização).
ranking_m = sorted(sim_medico.items(), key=lambda x: -x[1])
medico_principal = ranking_m[0][0]
clusters_medico = {spk for spk, s in sim_medico.items()
                   if s >= SIM_MEDICO_MIN or spk == medico_principal}

papeis = {spk: "MEDICO" for spk in clusters_medico}
restantes = [spk for spk in centroides if spk not in clusters_medico]

# Paciente entre os não-médicos: por enrollment (certo) ou heurística (conferir)
if ENROLL_PACIENTE and restantes:
    ref_p = emb_ref(REF_PACIENTE)
    sim_p = {spk: _cos(ref_p, centroides[spk]) for spk in restantes}
    paciente = max(sim_p, key=sim_p.get)
    papeis[paciente] = "PACIENTE"
    restantes = [spk for spk in restantes if spk != paciente]
elif restantes:
    paciente = max(restantes, key=lambda spk: tempo_fala.get(spk, 0))
    papeis[paciente] = "PACIENTE"
    restantes = [spk for spk in restantes if spk != paciente]

# Demais não-médicos viram acompanhantes, ordenados por tempo de fala
for i, spk in enumerate(sorted(restantes, key=lambda s: -tempo_fala.get(s, 0)), 1):
    papeis[spk] = f"ACOMPANHANTE_{i}"

print("Mapa de papéis:", papeis)

# Avisos de qualidade
if len(clusters_medico) > 1:
    print(f"  Medico distribuido em {len(clusters_medico)} clusters (provavel divisao) -> unidos.")
if len(ranking_m) > 1 and (ranking_m[0][1] - ranking_m[1][1]) < MARGEM_AMBIGUA:
    print("  Dois falantes muito proximos da referencia do medico -> confira manualmente.")
if ranking_m and ranking_m[0][1] < 0.30:
    print("  Similaridade do medico baixa -> a referencia pode estar curta/ruidosa.")
if not ENROLL_PACIENTE and restantes:
    print("  Paciente vs acompanhante definido por heuristica (tempo de fala) -> CONFERIR.")

import numpy as np
import matplotlib.pyplot as plt

# monta os vetores: referência do médico + cada falante (e ref. paciente se houver)
vetores = {"REF_MÉDICO": ref_m}
for spk, c in centroides.items():
    vetores[f"{spk} ({papeis.get(spk,'?')})"] = c
if ENROLL_PACIENTE:
    vetores["REF_PACIENTE"] = emb_ref(REF_PACIENTE)

nomes = list(vetores)
M = np.array([vetores[n] for n in nomes])
# matriz de similaridade de cosseno
Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
S = Mn @ Mn.T

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(S, cmap="viridis", vmin=0, vmax=1)
ax.set_xticks(range(len(nomes))); ax.set_xticklabels(nomes, rotation=45, ha="right")
ax.set_yticks(range(len(nomes))); ax.set_yticklabels(nomes)
for i in range(len(nomes)):
    for j in range(len(nomes)):
        ax.text(j, i, f"{S[i,j]:.2f}", ha="center", va="center",
                color="white" if S[i,j] < 0.6 else "black", fontsize=9)
fig.colorbar(im, label="similaridade de cosseno")
ax.set_title("Similaridade entre vozes")
plt.tight_layout(); plt.show()


# ===== 5. SAÍDA: .txt legível + .json estruturado =====
import json

def mmss(t):
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"

linhas, turnos_saida = [], []
for t in turnos:                                   # <- itera os TURNOS, não result["segments"]
    txt = t["text"].strip()
    if not txt:
        continue
    spk = t["speaker"]
    papel = papeis.get(spk, "DESCONHECIDO")
    turnos_saida.append({
        "start": round(t["start"], 2), "end": round(t["end"], 2),
        "speaker": spk, "papel": papel, "text": txt,
    })
    linhas.append(f"[{papel} {mmss(t['start'])}] {txt}")

texto = "\n".join(linhas)
print(texto)

with open("transcricao_consulta.txt", "w", encoding="utf-8") as f:
    f.write(texto)

with open("transcricao_consulta.json", "w", encoding="utf-8") as f:
    json.dump({
        "audio": AUDIO_CONSULTA, "papeis": papeis,
        "tempo_fala_s": {k: round(v, 1) for k, v in tempo_fala.items()},
        "turnos": turnos_saida,
    }, f, ensure_ascii=False, indent=2)

print("\nSalvos: transcricao_consulta.txt, transcricao_consulta.json")



No futuro vamos implementar em stream também


!pip install -q faster-whisper # para parecer diminuir  alatência

# ======================================
# EXPORTAR CADA SPEAKER COMO WAV
# ======================================

!pip install pydub -q

from pydub import AudioSegment

sound = AudioSegment.from_wav(AUDIO_CONSULTA)

for i, row in diarize_segments.iterrows():

    start = int(row["start"] * 1000)
    end = int(row["end"] * 1000)
    speaker = row["speaker"]

    trecho = sound[start:end]

    nome_saida = f"{speaker}_{i}.wav"

    trecho.export(nome_saida, format="wav")

    print(f"Salvo: {nome_saida}")
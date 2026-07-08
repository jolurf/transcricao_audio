# Handoff — Pipeline de transcrição de consultas médicas com identificação de falantes

> Documento para um agente (Claude local / Claude Code) continuar o desenvolvimento.
> Leia a seção **3 (Lições aprendidas)** antes de tocar no código — ela evita repetir bugs já resolvidos.

---

## 1. Contexto e escopo

O objetivo desta etapa é **transcrever o áudio de uma consulta médica e separar as falas por papel** (MÉDICO, PACIENTE, ACOMPANHANTE), produzindo um texto rotulado limpo. O médico é identificado com certeza por uma amostra de voz de referência (*enrollment*); os demais são separados pela diarização.

**Fora de escopo nesta etapa:** geração de sumário de alta (é outro projeto) e a versão da fala em linguagem leiga para o paciente. Aqui é só a transcrição rotulada.

Cadeia de processamento:

```
áudio → WhisperX (transcrição + alinhamento) → pyannote (diarização)
      → re-segmentação por palavra → identificação do médico por embedding
      → rótulos por papel → saída .txt + .json
```

A identificação do médico depende de uma **base de dados de vozes de referência** (SQLite), que é cadastrada previamente.

---

## 2. Ambiente

- **Máquina local**, CPU apenas. GPU é Intel integrada (Iris Xe, sem CUDA).
- Portanto: `device="cpu"`, `compute_type="int8"`. **Não** há GPU NVIDIA — não tente instalar pacotes CUDA.
- Em CPU não existe o problema de cuDNN/ctranslate2 que ocorria no Colab (ver seção 3). É o cenário mais estável.
- Expectativa de velocidade: o modelo `inesc-id/WhisperLv3-X-PT-All` é um large-v3, pesado para CPU. 15–20s de áudio levam segundos a ~1 min; uma consulta longa pode levar vários minutos. Aceitável para desenvolvimento. Se a lentidão incomodar, trocar por um modelo menor é a alavanca.

### Instalação

```bash
python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # PyTorch CPU-only
pip install whisperx pyannote.audio sounddevice soundfile python-dotenv numpy matplotlib
```

A flag `--index-url .../cpu` é importante: instala o PyTorch sem dependências CUDA, evitando conflitos.

### Token do HuggingFace

Os modelos do pyannote são *gated*. É preciso, logado com o token, aceitar as condições de uso de `pyannote/embedding` e `pyannote/speaker-diarization-community-1` no site do HuggingFace.

O token **nunca** vai no código. Crie um `.env` na raiz:

```
HF_TOKEN=hf_seu_token_aqui
```

E adicione `.env` e `data/` ao `.gitignore` (ver seção 5).

---

## 3. Lições aprendidas (armadilhas já resolvidas) — LEIA ISTO

Estas são as causas reais de horas de depuração. Respeite-as.

### 3.1 O checkpoint `inesc-id/WhisperLv3-X-PT-All` devolve UM segmento gigante

Este modelo **não segmenta** a transcrição em frases — devolve `result["segments"]` com um único segmento cobrindo o áudio inteiro, com o texto de todos os falantes concatenado. As **palavras** (`segment["words"]`) têm timestamps e rótulo de falante corretos, mas o segmento, não.

**Consequência:** `assign_word_speakers` decide o falante *por segmento*. Com um segmento único, tudo recebe um rótulo só → "1 falante", errado.

**Regra de ouro do pipeline:** depois da diarização, **sempre trabalhe com `turnos`** (re-segmentados por palavra), **nunca com `result["segments"]`**. Toda função a jusante (embedding por falante, saída) deve iterar sobre `turnos`. Isto já está implementado em `resegmentar_por_falante` (seção 6).

> Sintoma de regressão: se a saída voltar a ter "1 falante" ou uma linha única gigante, alguém voltou a usar `result["segments"]` em vez de `turnos`.

### 3.2 Carregue o áudio uma vez e passe o ARRAY

Não passe o caminho do arquivo para `model.transcribe(...)`/`align(...)`/`diarize(...)`. Faça `audio = whisperx.load_audio(path)` **uma vez** e passe `audio` (o array) para as três etapas. Passar o caminho direto: (a) não ativa o VAD/batching do WhisperX corretamente e piora a segmentação; (b) pode gerar descompasso de timestamps entre transcrição e diarização, fazendo o casamento de falantes falhar.

### 3.3 Carregue os modelos UMA vez (não a cada execução)

Recarregar `whisperx.load_model` / `DiarizationPipeline` repetidamente empilha cópias na memória até estourar a RAM. Separe "carregar modelos" de "processar áudio". No código abaixo isto está em `carregar_modelos()` com cache em variáveis de módulo.

### 3.4 Colisão de variável `turnos`

Houve um bug em que a célula de saída fazia `turnos, linhas = [], []`, **sobrescrevendo** os turnos bons. Nunca reutilize o nome `turnos` para outra coisa. Na saída, use `turnos_saida`.

### 3.5 (Histórico, só Colab) cuDNN × ctranslate2

No Colab, o processo morria "de uma vez" (sem traceback Python) por incompatibilidade entre a versão do `ctranslate2` e o cuDNN da GPU. **Em CPU isto não acontece.** Registrado caso o projeto migre para um servidor com GPU NVIDIA: lá será preciso casar a versão do `ctranslate2` com o cuDNN instalado (ctranslate2 ≥4.5 requer cuDNN 9.x).

### 3.6 O modelo de embedding dá similaridades altas com facilidade

O `pyannote/embedding` produziu cosseno de ~0.64 entre uma referência masculina e um cluster feminino. Ou seja, **valores absolutos de similaridade são altos** — o que importa é o *gap* entre o falante certo e os demais, não o valor absoluto. Calibrar `SIM_MEDICO_MIN` olhando o vale entre os dois (ver seção 7).

### 3.7 Conflito de numpy 2.x

O whisperx e o pyannote ainda esperam **numpy 1.x**. Se o ambiente trouxer numpy 2.x, ocorrem erros de ABI/compilação (em `scipy`, `scikit-learn`, `sentence-transformers`). A correção é pinar a stack:

```bash
pip install "numpy==1.26.4" "scipy==1.13.1" "scikit-learn==1.5.2"
```

Faça isto **depois** de instalar whisperx/pyannote (eles podem puxar numpy 2.x) e, se já tiver importado numpy na sessão, reinicie o interpretador. Em projeto local, fixe essas versões no `requirements.txt`.

---

## 4. Planejamento do sistema e decisões de design

Esta seção registra **por que** o sistema é assim — o raciocínio, as alternativas consideradas e os trade-offs. É o que evita que uma reescrita futura desfaça decisões que foram tomadas por um motivo.

### 4.1 Princípio central: "separar" e "identificar" são duas tarefas diferentes

O erro conceitual mais fácil de cometer é tratar a diarização como se ela "reconhecesse" pessoas. Ela não reconhece — ela **separa**. A diarização (pyannote) agrupa trechos por similaridade de voz e devolve rótulos **anônimos e arbitrários** (`SPEAKER_00`, `SPEAKER_01`), sem nenhuma noção de quem é médico ou paciente. Em uma consulta nova, o médico tanto pode cair em `SPEAKER_00` quanto em `SPEAKER_01`.

Logo, o sistema tem **duas camadas** que não devem ser confundidas:
1. **Separação** (diarização) → "quantas vozes há e quando cada uma fala".
2. **Identificação** (embedding + referência) → "qual dessas vozes é o médico".

Todo o resto do design decorre dessa separação de responsabilidades.

### 4.2 Por que diarização, e não "filtro de voz"

Consideramos dois caminhos: (a) diarização com pyannote; (b) *target speaker extraction* — dar uma amostra da voz do médico e usar um modelo para suprimi-la/extraí-la do áudio.

Decisão: **diarização**, por dois motivos.
- O entregável desta etapa é **texto rotulado**, e a diarização entrega isso diretamente. O caminho (b) produz *áudio* isolado, que ainda precisaria ser transcrito — uma etapa a mais que pode introduzir artefatos e piorar a transcrição.
- Um "filtro" clássico de DSP (equalização, subtração espectral) **não separa vozes**: médico e paciente ocupam as mesmas faixas de frequência; não dá para "subtrair" uma pessoa como se subtrai um chiado. O que de fato faria o caminho (b) é um modelo neural pesado (família VoiceFilter/SpeakerBeam), e a maioria é treinada em inglês — risco em PT.

O caminho (b) tem um nicho legítimo, mas estreito: **resgatar trechos de fala sobreposta**, onde a diarização erra. Reservado para o futuro como um *híbrido* (diarização como espinha dorsal + extração só nos trechos sobrepostos), e **somente se** a sobreposição se provar um problema real nos dados.

### 4.3 A assimetria das referências (a chave de tudo)

Há uma assimetria fundamental que molda toda a identificação: **só o médico tem uma referência de voz confiável e reutilizável.** O médico é o mesmo em todas as consultas — dá para fazer *enrollment* uma vez e reusar. O paciente muda a cada consulta; não há referência prévia dele.

Por isso o sistema é construído em torno da única voz conhecida:
- **Médico** = o cluster mais parecido com a referência (identificação garantida).
- **Todo o resto** = "não-médico", separado por eliminação.
- **Paciente vs. acompanhante** entre os não-médicos: a diarização os *separa* bem (clusters distintos), mas *rotular* qual é qual exige uma âncora a mais. Sem ela, são indistinguíveis por papel.

Daí as duas estratégias para o paciente:
- **Padrão (heurística):** entre os não-médicos, quem fala mais tempo é provavelmente o paciente. Marcado como "conferir". Erra quando o acompanhante domina (paciente idoso, criança).
- **Opcional (`ENROLL_PACIENTE=True`):** gravar ~15s do paciente no início da consulta e identificá-lo por referência, como o médico. Mais confiável, ao custo de uma etapa de coleta.

### 4.4 Identificação do médico: enrollment + cosseno

A identificação compara o **embedding** (vetor de 512-D) de cada cluster da consulta com o embedding da referência do médico, por **similaridade de cosseno**. Decisões embutidas:
- **Múltiplas amostras por pessoa** melhoram a robustez (microfones/dias diferentes). A comparação usa o **melhor match** (`max` do cosseno) entre todas as amostras cadastradas do médico.
- **Médico dividido em 2 clusters:** com `MAX_SPEAKERS` alto, a diarização às vezes parte o médico (perto/longe do microfone). Tratamento: qualquer cluster acima de `SIM_MEDICO_MIN` é unido ao médico — não só o melhor.
- **Limiar é relativo, não absoluto** (lição 3.6): calibra-se pelo *gap* entre médico e não-médicos.

### 4.5 Camada de dados: o que guardar, onde e por quê

- **Embedding como BLOB no SQLite.** Um embedding tem 512×4 ≈ **2 KB** — guardar no banco é trivial e mantém **uma única fonte da verdade**. Foi considerado guardar embeddings como arquivos `.npy` separados (pasta `data/embedding/`), mas isso duplicaria o dado em dois lugares (banco + arquivo), criando risco de dessincronização. Rejeitado.
- **Áudio cru como arquivo** em `data/voices/<uid>.wav` (~1 MB por 15s, ~500× o embedding). Fica fora do banco para não inchá-lo. É **opcional** — ver 4.6 e LGPD.
- **Identificador único: UUID** (`uuid.uuid4().hex`). Considerou-se usar o nome da pessoa (quebra com homônimos e ao gravar 2ª amostra) e o `id` autoincrement do banco (só existe após o INSERT, exigindo vai-e-volta). O UUID é gerado antes de tudo, serve de nome de arquivo e de coluna `uid UNIQUE`, e é o que faz as pastas "comunicarem": o mesmo `uid` aparece no `.wav` e na linha do banco.
- **Nota conceitual:** "hashtable" (dict em memória) **não** é a ferramenta para ID persistente — ela não persiste nem gera ID. Para ID determinístico que detecta áudio duplicado, a alternativa seria `sha256` do conteúdo; optou-se por UUID pela simplicidade.

### 4.6 Política de retenção do áudio cru (decisão de LGPD)

Decidiu-se **separar** áudio cru de embedding justamente para permitir **retenção diferente**:
- **Referências de equipe (médicos):** podem manter o `.wav` cru (auditoria, re-extrair embedding se o modelo mudar). O médico consente como parte do trabalho.
- **Paciente real:** recomenda-se **não** guardar o `.wav` — só o embedding (`cadastrar_voz(..., guardar_audio=False)`). Embedding é menos sensível que a voz crua; isso é minimização de dados. O schema suporta `audio_path` NULL.

### 4.7 Arquitetura batch (atual) vs. streaming (futuro)

O sistema hoje é **batch/offline**: pega o arquivo inteiro → transcreve → diariza → identifica. Isso é o correto para o objetivo atual (transcrever a consulta **depois** que ela termina).

**Streaming (tempo real) é uma arquitetura diferente, não uma flag.** Por quê:
- A diarização do pyannote é **inerentemente offline**: ela faz *clustering* sobre o áudio inteiro para decidir quantos falantes há e quem é quem. Em tempo real, você não tem o áudio inteiro — diarização *online* é um problema distinto e mais difícil (o número de falantes muda ao vivo, atribuições precisam ser revisadas retroativamente).
- O `faster-whisper` ajuda na **latência da transcrição**, mas não resolve a diarização online.
- A re-segmentação por palavra (lição 3.1) assume que você tem todas as palavras com timestamp — em stream, isso chega aos poucos.

Conclusão de planejamento: **manter batch agora.** Streaming é um marco futuro que provavelmente exigirá outra pilha de diarização (ex.: `diart`, ou pyannote em modo incremental) e uma revisão da identificação. Não tentar adaptar o código atual "na marra" para stream.

### 4.8 Modelo e ambiente

- **`inesc-id/WhisperLv3-X-PT-All`** foi escolhido por ser ajustado para PT. Custo: o bug do segmento único (lição 3.1), contornado pela re-segmentação. Alternativa, se a qualidade em jargão de cardiologia decepcionar: testar outro checkpoint PT ou um `large-v3` genérico.
- **CPU** (Intel iGPU, sem CUDA): cenário mais estável, sem o inferno de cuDNN. Custo: latência maior — aceitável para batch de desenvolvimento.

---

## 5. Estrutura de pastas

```
projeto/
├── .env                 # HF_TOKEN (NÃO comitar)
├── .gitignore
├── config.py            # parâmetros e caminhos
├── db.py                # base de dados de referências (SQLite)
├── audio.py             # gravação local (sounddevice)
├── embeddings.py        # modelo de embedding + funções de embedding
├── pipeline.py          # transcrição + diarização + re-segmentação + identificação
├── cadastro.py          # cadastrar_voz (grava → embedding → banco)
├── saida.py             # exportação .txt / .json
├── viz.py               # matriz de similaridade (matplotlib)
├── main.py              # exemplo de uso ponta a ponta
└── data/
    ├── database/
    │   └── referencias_voz.db
    └── voices/
        └── <uid>.wav
```

`.gitignore`:

```
.env
data/
venv/
__pycache__/
*.pyc
```

> O `data/` fica de fora do git: contém dados biométricos (voz) e o banco. Mesmo cuidado do token.

---

## 6. Código

### 6.1 `config.py`

```python
import os
from dotenv import load_dotenv

BASE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE, ".env"))

HF_TOKEN = os.getenv("HF_TOKEN")
assert HF_TOKEN, "HF_TOKEN ausente — crie um .env com HF_TOKEN=..."

# Modelo e idioma
WHISPER_MODEL = "inesc-id/WhisperLv3-X-PT-All"
IDIOMA        = "pt"

# Execução (Intel iGPU = sem CUDA → CPU)
DEVICE       = "cpu"
COMPUTE_TYPE = "int8"

# Diarização: médico + paciente + até 2 acompanhantes
MIN_SPEAKERS = 2
MAX_SPEAKERS = 4

# Limiares de identificação (CALIBRAR — ver seção 7)
SIM_MEDICO_MIN = 0.50   # acima disso, um cluster é tratado como médico
MARGEM_AMBIGUA = 0.10   # se 2 clusters ficam a < isso da referência, marca ambíguo
DUR_MIN_EMB    = 1.0    # ignora turnos < 1s ao montar o embedding (ruidosos)

# Áudio
SAMPLE_RATE = 16000     # WhisperX e pyannote esperam 16 kHz mono

# Caminhos
DB_PATH    = os.path.join(BASE, "data", "database", "referencias_voz.db")
VOICES_DIR = os.path.join(BASE, "data", "voices")

# Identificar o paciente por enrollment? (senão, heurística por tempo de fala)
ENROLL_PACIENTE = False
```

### 6.2 `db.py`

```python
import os, io, uuid, sqlite3, datetime
import numpy as np
import soundfile as sf
from config import DB_PATH, VOICES_DIR, SAMPLE_RATE

def _connect(path=DB_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    os.makedirs(VOICES_DIR, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("""
        CREATE TABLE IF NOT EXISTS referencias (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uid TEXT NOT NULL UNIQUE,        -- identificador único da gravação (UUID)
            nome TEXT NOT NULL,
            papel TEXT NOT NULL,             -- MEDICO, PACIENTE, ...
            criado_em TEXT NOT NULL,
            dim INTEGER NOT NULL,
            audio_path TEXT,                 -- caminho do .wav (pode ser NULL)
            embedding BLOB NOT NULL          -- vetor 512-D serializado (~2 KB)
        )
    """)
    con.commit()
    return con

def salvar_referencia(nome, papel, embedding, audio=None, sr=SAMPLE_RATE, path=DB_PATH):
    """Salva uma referência. Se `audio` (array) for dado, grava o .wav em data/voices/.
    audio=None → guarda só o embedding (recomendado p/ PACIENTE; ver LGPD)."""
    uid = uuid.uuid4().hex
    audio_path = None
    if audio is not None:
        os.makedirs(VOICES_DIR, exist_ok=True)
        audio_path = os.path.join(VOICES_DIR, f"{uid}.wav")
        sf.write(audio_path, np.asarray(audio, dtype=np.float32).ravel(), sr)

    emb = np.asarray(embedding, dtype=np.float32).ravel()
    buf = io.BytesIO(); np.save(buf, emb)

    con = _connect(path)
    con.execute("""INSERT INTO referencias
        (uid, nome, papel, criado_em, dim, audio_path, embedding)
        VALUES (?,?,?,?,?,?,?)""",
        (uid, nome, papel, datetime.datetime.now().isoformat(timespec="seconds"),
         emb.size, audio_path, buf.getvalue()))
    con.commit(); con.close()
    print(f"Salvo: {nome} ({papel}) | uid={uid}" +
          (f" | {audio_path}" if audio_path else " | sem áudio cru"))
    return uid

def carregar_referencias(papel=None, nome=None, path=DB_PATH):
    con = _connect(path)
    q = "SELECT id, uid, nome, papel, criado_em, audio_path, embedding FROM referencias"
    cond, args = [], []
    if papel: cond.append("papel = ?"); args.append(papel)
    if nome:  cond.append("nome = ?");  args.append(nome)
    if cond:  q += " WHERE " + " AND ".join(cond)
    rows = con.execute(q, args).fetchall(); con.close()
    return [{"id": r[0], "uid": r[1], "nome": r[2], "papel": r[3], "criado_em": r[4],
             "audio_path": r[5], "embedding": np.load(io.BytesIO(r[6]))} for r in rows]

def listar_referencias(path=DB_PATH):
    con = _connect(path)
    rows = con.execute(
        "SELECT id, nome, papel, criado_em, dim, audio_path FROM referencias ORDER BY id"
    ).fetchall(); con.close()
    if not rows:
        print("(banco vazio)"); return
    for rid, nome, papel, criado, dim, ap in rows:
        print(f"  #{rid}  {nome:<15} {papel:<14} {criado}  dim={dim}  audio={'sim' if ap else 'não'}")

def deletar_referencia(rid, path=DB_PATH):
    con = _connect(path)
    row = con.execute("SELECT audio_path FROM referencias WHERE id = ?", (rid,)).fetchone()
    con.execute("DELETE FROM referencias WHERE id = ?", (rid,))
    con.commit(); con.close()
    if row and row[0] and os.path.exists(row[0]):
        os.remove(row[0])
    print(f"Referência #{rid} removida.")
```

### 6.3 `audio.py`

```python
import sounddevice as sd
import soundfile as sf
import numpy as np
from config import SAMPLE_RATE

def gravar_audio(segundos=15, nome_arquivo=None, sr=SAMPLE_RATE):
    """Grava do microfone local. Retorna o array (e salva em disco se nome_arquivo)."""
    print(f"🔴 Gravando {segundos}s — fale agora, sozinho(a) e em ambiente silencioso...")
    audio = sd.rec(int(segundos * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    audio = audio.ravel()
    if nome_arquivo:
        sf.write(nome_arquivo, audio, sr)
        print(f"✅ Salvo: {nome_arquivo}")
    return audio
```

### 6.4 `embeddings.py`

```python
import os, tempfile
import numpy as np
import soundfile as sf
from collections import defaultdict
from pyannote.audio import Model, Inference
from pyannote.core import Segment
from config import HF_TOKEN, DUR_MIN_EMB, SAMPLE_RATE

_emb_model = Model.from_pretrained("pyannote/embedding", token=HF_TOKEN)
_inf = Inference(_emb_model, window="whole")

def _cos(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def emb_de_arquivo(path):
    """Embedding de um arquivo inteiro (pessoa falando sozinha)."""
    return np.asarray(_inf(path)).ravel()

def emb_de_array(audio, sr=SAMPLE_RATE):
    """Embedding de um array de áudio (grava .wav temporário, extrai, apaga)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, np.asarray(audio, dtype=np.float32).ravel(), sr)
        nome = tmp.name
    try:
        return np.asarray(_inf(nome)).ravel()
    finally:
        os.remove(nome)

def emb_por_falante(path, turnos, dur_min=DUR_MIN_EMB):
    """Centroide de embedding por falante, a partir dos TURNOS re-segmentados.
    IMPORTANTE: usa `turnos`, NUNCA result['segments'] (ver lição 3.1)."""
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
            pass  # trecho na borda do arquivo, etc.
    cent = {spk: np.mean(v, axis=0) for spk, v in acc.items() if v}
    return cent, dict(dur)
```

### 6.5 `cadastro.py`

```python
from audio import gravar_audio
from embeddings import emb_de_array
from db import salvar_referencia

def cadastrar_voz(nome, papel, segundos=15, guardar_audio=True):
    """Grava ~15s, extrai o embedding e persiste no banco.
    guardar_audio=False → salva só o embedding (recomendado p/ PACIENTE)."""
    audio = gravar_audio(segundos=segundos)
    emb = emb_de_array(audio)
    return salvar_referencia(nome, papel, emb, audio=audio if guardar_audio else None)
```

### 6.6 `pipeline.py`

```python
import whisperx
from whisperx.diarize import DiarizationPipeline
from config import (WHISPER_MODEL, IDIOMA, DEVICE, COMPUTE_TYPE, HF_TOKEN,
                    MIN_SPEAKERS, MAX_SPEAKERS, SIM_MEDICO_MIN, MARGEM_AMBIGUA,
                    ENROLL_PACIENTE)
from embeddings import emb_por_falante, _cos
from db import carregar_referencias

# --- modelos carregados UMA vez (cache de módulo) ---
_model = _model_a = _meta = _diar = None

def carregar_modelos():
    global _model, _model_a, _meta, _diar
    if _model is None:
        print("Carregando modelos (uma vez)...")
        _model = whisperx.load_model(WHISPER_MODEL, device=DEVICE,
                                     compute_type=COMPUTE_TYPE, language=IDIOMA, task="transcribe")
        _model_a, _meta = whisperx.load_align_model(language_code=IDIOMA, device=DEVICE)
        _diar = DiarizationPipeline(token=HF_TOKEN, device=DEVICE)
    return _model, _model_a, _meta, _diar

def resegmentar_por_falante(result, gap_max=1.0):
    """Re-segmenta por falante a partir das PALAVRAS.
    Necessário porque o checkpoint inesc-id devolve UM segmento gigante (lição 3.1)."""
    palavras = []
    for seg in result["segments"]:
        for w in seg.get("words", []):
            if "start" in w and "speaker" in w:
                palavras.append(w)
    palavras.sort(key=lambda w: w["start"])
    turnos, atual = [], None
    for w in palavras:
        novo = (atual is None or w["speaker"] != atual["speaker"]
                or w["start"] - atual["end"] > gap_max)
        if novo:
            atual = {"speaker": w["speaker"], "start": w["start"],
                     "end": w["end"], "text": w["word"]}
            turnos.append(atual)
        else:
            atual["end"] = w["end"]
            atual["text"] += " " + w["word"]
    return turnos

def transcrever(audio_path):
    """Áudio → turnos rotulados por falante (SPEAKER_xx, ainda sem papel)."""
    model, model_a, meta, diar = carregar_modelos()
    audio = whisperx.load_audio(audio_path)            # carrega UMA vez (lição 3.2)
    result = model.transcribe(audio, batch_size=8)
    result = whisperx.align(result["segments"], model_a, meta, audio, DEVICE,
                            return_char_alignments=False)
    diarize_segments = diar(audio, min_speakers=MIN_SPEAKERS, max_speakers=MAX_SPEAKERS)
    result = whisperx.assign_word_speakers(diarize_segments, result)
    return resegmentar_por_falante(result)             # SEMPRE retorna turnos, não result

def identificar_papeis(audio_path, turnos, nome_medico=None):
    """Atribui MEDICO / PACIENTE / ACOMPANHANTE_n aos SPEAKER_xx."""
    centroides, tempo_fala = emb_por_falante(audio_path, turnos)

    refs_m = carregar_referencias(papel="MEDICO", nome=nome_medico)
    if not refs_m:
        raise RuntimeError("Sem referência de MEDICO no banco. Use cadastrar_voz primeiro.")
    # similaridade = melhor match entre TODAS as amostras do médico
    sim_medico = {spk: max(_cos(r["embedding"], c) for r in refs_m)
                  for spk, c in centroides.items()}

    ranking = sorted(sim_medico.items(), key=lambda x: -x[1])
    medico_principal = ranking[0][0]
    clusters_medico = {spk for spk, s in sim_medico.items()
                       if s >= SIM_MEDICO_MIN or spk == medico_principal}
    papeis = {spk: "MEDICO" for spk in clusters_medico}
    restantes = [spk for spk in centroides if spk not in clusters_medico]

    if ENROLL_PACIENTE and restantes:
        refs_p = carregar_referencias(papel="PACIENTE")
        if refs_p:
            sim_p = {spk: max(_cos(r["embedding"], centroides[spk]) for r in refs_p)
                     for spk in restantes}
            paciente = max(sim_p, key=sim_p.get)
            papeis[paciente] = "PACIENTE"
            restantes = [s for s in restantes if s != paciente]
    elif restantes:
        paciente = max(restantes, key=lambda s: tempo_fala.get(s, 0))  # heurística
        papeis[paciente] = "PACIENTE"
        restantes = [s for s in restantes if s != paciente]

    for i, spk in enumerate(sorted(restantes, key=lambda s: -tempo_fala.get(s, 0)), 1):
        papeis[spk] = f"ACOMPANHANTE_{i}"

    # avisos de qualidade
    if len(clusters_medico) > 1:
        print(f"[aviso] médico distribuído em {len(clusters_medico)} clusters → unidos.")
    if len(ranking) > 1 and (ranking[0][1] - ranking[1][1]) < MARGEM_AMBIGUA:
        print("[aviso] dois falantes muito próximos da ref. do médico → conferir.")
    if ranking and ranking[0][1] < 0.30:
        print("[aviso] similaridade do médico baixa → referência fraca/curta.")
    if not ENROLL_PACIENTE and restantes:
        print("[aviso] paciente vs acompanhante por heurística (tempo de fala) → conferir.")

    return papeis, sim_medico, tempo_fala
```

### 6.7 `saida.py`

```python
import json

def _mmss(t):
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"

def exportar(turnos, papeis, tempo_fala, audio_path,
             txt_path="transcricao_consulta.txt",
             json_path="transcricao_consulta.json"):
    linhas, turnos_saida = [], []          # nunca reusar o nome `turnos` (lição 3.4)
    for t in turnos:                       # itera TURNOS, nunca result['segments']
        txt = t["text"].strip()
        if not txt:
            continue
        papel = papeis.get(t["speaker"], "DESCONHECIDO")
        turnos_saida.append({"inicio": round(t["start"], 2), "fim": round(t["end"], 2),
                             "falante": t["speaker"], "papel": papel, "texto": txt})
        linhas.append(f"[{papel} {_mmss(t['start'])}] {txt}")

    texto = "\n".join(linhas)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(texto)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"audio": audio_path, "papeis": papeis,
                   "tempo_fala_s": {k: round(v, 1) for k, v in tempo_fala.items()},
                   "turnos": turnos_saida}, f, ensure_ascii=False, indent=2)
    print(texto)
    print(f"\nSalvos: {txt_path}, {json_path}")
    return texto
```

### 6.8 `viz.py` — matriz de similaridade

```python
import numpy as np
import matplotlib.pyplot as plt
from embeddings import emb_por_falante
from db import carregar_referencias

def matriz_similaridade(audio_path, turnos, papeis, nome_medico=None):
    centroides, _ = emb_por_falante(audio_path, turnos)
    vetores = {}
    for r in carregar_referencias(papel="MEDICO", nome=nome_medico):
        vetores[f"REF_MED:{r['nome']}"] = r["embedding"]
    for spk, c in centroides.items():
        vetores[f"{spk} ({papeis.get(spk, '?')})"] = c

    nomes = list(vetores)
    M = np.array([vetores[n] for n in nomes])
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    S = Mn @ Mn.T

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(S, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(nomes))); ax.set_xticklabels(nomes, rotation=45, ha="right")
    ax.set_yticks(range(len(nomes))); ax.set_yticklabels(nomes)
    for i in range(len(nomes)):
        for j in range(len(nomes)):
            ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center",
                    color="white" if S[i, j] < 0.6 else "black", fontsize=9)
    fig.colorbar(im, label="similaridade de cosseno")
    ax.set_title("Similaridade entre vozes")
    plt.tight_layout(); plt.show()
    return S
```

### 6.9 `main.py` — uso ponta a ponta

```python
from cadastro import cadastrar_voz
from db import listar_referencias
from pipeline import transcrever, identificar_papeis
from saida import exportar

# --- 1) cadastrar a voz do médico (uma vez) ---
# cadastrar_voz("Carlos", "MEDICO", segundos=15)
# listar_referencias()

# --- 2) transcrever uma consulta ---
AUDIO = "consulta.wav"
turnos = transcrever(AUDIO)
papeis, sim, tempo = identificar_papeis(AUDIO, turnos, nome_medico="Carlos")
exportar(turnos, papeis, tempo, AUDIO)
```

---

## 7. Calibração dos limiares

Os valores em `config.py` são pontos de partida. Para calibrar:

1. Rode `transcrever` + `identificar_papeis` em 3–5 consultas (ou testes) com papéis já conhecidos.
2. Olhe `sim_medico` (similaridade de cada falante com a referência do médico) e a `viz.matriz_similaridade`.
3. **`SIM_MEDICO_MIN`** deve ficar no *vale* entre a similaridade do médico (alta) e a dos não-médicos (baixa). Lembrete da lição 3.6: os valores absolutos são altos; o que importa é o gap. Se médico ≈ 0.80 e paciente ≈ 0.55, um limiar de 0.65–0.70 separa bem.
4. **`MAX_SPEAKERS`**: se um acompanhante está sendo fundido com o paciente, suba; se aparecem falantes "fantasmas", abaixe.
5. **Heurística paciente/acompanhante**: erra quando o acompanhante domina a fala (paciente idoso, criança). Se for comum, ligue `ENROLL_PACIENTE` e cadastre a voz do paciente no início da consulta.

**Múltiplas amostras por pessoa** melhoram a robustez: cadastre o médico em microfones/dias diferentes; a identificação já usa o melhor match entre todas as amostras (`max` de cosseno).

---

## 8. LGPD — atenção (contexto: InCor, dados de paciente)

- **Embedding de voz é dado biométrico** (categoria especial na LGPD). O banco `referencias_voz.db` e os `.wav` em `data/voices/` entram na governança de dados do projeto: onde ficam, quem acessa, consentimento da coleta.
- **Minimização:** para PACIENTE real, prefira `cadastrar_voz(..., guardar_audio=False)` — guarda só o embedding, não a voz crua (a voz é muito mais sensível). O schema suporta `audio_path` NULL.
- **Áudio cru** das referências de equipe (médicos, que consentem como parte do trabalho) pode ser mantido para auditoria/re-extração de embedding.
- **Processamento 100% local:** WhisperX e pyannote rodam offline após baixar os modelos. Nenhum áudio sai da máquina. Manter assim.
- `data/` e `.env` **nunca** vão para o git (já no `.gitignore`).
- Alinhar a política de retenção e consentimento com o orientador (Prof. Marco Antonio Gutierrez) antes de coletar voz de paciente real.

---

## 9. Estado atual e próximos passos

**Funcionando (validado em áudio de teste TTS de 2 vozes):**
- Transcrição + alinhamento + diarização (2 falantes corretamente separados).
- Re-segmentação por palavra (contorna o bug do segmento único).
- Identificação do médico por embedding + cosseno.
- Esqueleto da base de dados de referências.

**A fazer / validar:**
1. Testar em **áudio real de consulta** com sobreposição de fala e timbres parecidos — o TTS é o caso fácil e não estressa os limiares.
2. Validar o caso de **3+ falantes** (acompanhante) de verdade.
3. **Calibrar `SIM_MEDICO_MIN`** com números reais (seção 7).
4. Decidir a política de **áudio cru vs só embedding** para paciente (seção 8).
5. Avaliar erro de transcrição em **jargão de cardiologia** (FEVE, IECA, nomes de fármacos) — usar os timestamps do `.json` para auditar trechos contra o áudio.
6. (Opcional) Permitir escolher o médico da consulta por nome quando houver vários cadastrados.

**Não regredir:** as 7 lições da seção 3, em especial — sempre `turnos`, nunca `result["segments"]`.

### 9.1 Roadmap de evolução (marcos futuros)

Itens já cogitados, mantidos aqui para não se perderem. **Não** implementar agora; cada um é um marco com suas próprias decisões.

- **Export de cada falante como `.wav`.** Recortar o áudio por turno/falante (`pydub` + os tempos dos `turnos`) e salvar. Útil para auditoria. Atenção: recortar a partir de `turnos` (não de `diarize_segments` cru) para bater com o texto rotulado; e para "todo o áudio do médico", concatenar os turnos do médico em um único arquivo em vez de gerar dezenas de fragmentos.
- **`faster-whisper` para reduzir latência.** Pode acelerar a transcrição (é o backend que o WhisperX já usa por baixo). Ajuda na velocidade em CPU, mas **não** resolve diarização — é só a etapa de ASR.
- **Streaming / tempo real.** Marco maior, **muda a arquitetura** (ver seção 4.7). A diarização do pyannote é offline por natureza; streaming exigirá diarização *online* (ex.: `diart`) e revisão da identificação e da re-segmentação. Não adaptar o código batch atual "na marra".
- **Híbrido com extração de fala sobreposta.** Só se a sobreposição se provar um problema real nos dados (ver seção 4.2).
- **Integração com o pipeline de RAG / sumário de alta.** É o destino final do texto rotulado, mas é outro projeto — fora de escopo aqui.

> Princípio para os marcos acima: validar primeiro se o problema que eles resolvem **existe de fato** nos dados reais antes de construir a solução. A maior parte deles só se justifica diante de evidência (sobreposição pesada, necessidade de tempo real), não por antecipação.

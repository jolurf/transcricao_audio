# Transcrição de consultas médicas com identificação de falantes

Transcreve o áudio de uma consulta e separa as falas por papel (MÉDICO, PACIENTE,
ACOMPANHANTE), produzindo um texto rotulado. O médico é identificado por uma amostra
de voz de referência (*enrollment*) guardada numa base SQLite; os demais saem da
diarização. Processamento **100% local** (CPU).

> **Documentação completa de design e armadilhas: [`HANDOFF_transcricao_consulta.md`](HANDOFF_transcricao_consulta.md).**
> Leia a §3 (lições aprendidas) antes de mexer no pipeline. Regra de ouro: a jusante
> da diarização, sempre `turnos`, nunca `result["segments"]`.

## Arquitetura

Cadeia de processamento (batch/offline):

```
áudio → WhisperX (transcrição + alinhamento) → pyannote (diarização)
      → re-segmentação por palavra → identificação do médico por embedding
      → rótulos por papel → saída .txt + .json
```

**Duas camadas que não se confundem** (HANDOFF §4.1):

1. **Separação** (diarização, pyannote) → "quantas vozes há e quando cada uma fala".
   Devolve rótulos anônimos e arbitrários (`SPEAKER_00`, `SPEAKER_01`) — não sabe quem
   é médico ou paciente.
2. **Identificação** (embedding + referência) → "qual dessas vozes é o médico".
   Compara o embedding de cada cluster com a voz de referência do médico por
   similaridade de cosseno.

**Assimetria das referências** (§4.3): só o médico tem voz de referência reutilizável
(o mesmo em toda consulta → *enrollment* uma vez). O resto é "não-médico", separado por
eliminação. Entre os não-médicos, o paciente sai por **heurística** (quem fala mais) ou,
se `ENROLL_PACIENTE=True`, por enrollment próprio.

**Por que re-segmentar por palavra** (§3.1): o checkpoint `inesc-id/WhisperLv3-X-PT-All`
devolve **um único segmento gigante** com o texto de todos os falantes concatenado. Só as
*palavras* têm falante/timestamp corretos. Por isso `resegmentar_por_falante` reconstrói
os turnos a partir das palavras, e todo o resto do pipeline trabalha com `turnos`.

**Camada de dados** (§4.5): cada referência = 1 linha no SQLite com o embedding (512-D,
~2 KB) como BLOB e um `uid` (UUID). O `.wav` cru é **opcional** e fica em `data/voices/<uid>.wav`
(fora do banco, para permitir retenção diferente por LGPD — ver abaixo).

## Instalação

```bash
bash create_env.sh
source venv/bin/activate
```

Depois: crie um `.env` com `HF_TOKEN=hf_...` e, no HuggingFace (logado com esse token),
aceite os termos de `pyannote/embedding` e `pyannote/speaker-diarization-community-1`
(modelos *gated*). No 1º uso, os modelos são baixados (alguns GB).

## Uso (CLI — `main.py`)

```bash
# 1) cadastrar a voz do médico (uma vez) — grava ~15s do microfone
python main.py cadastrar --nome Carlos --papel MEDICO --segundos 15
#    ou a partir de um .wav já existente (ex.: gravado no Colab):
python main.py cadastrar --nome Carlos --papel MEDICO --arquivo embed.wav

# 2) (opcional) cadastrar o paciente sem guardar a voz crua (LGPD)
python main.py cadastrar --nome Maria --papel PACIENTE --sem-audio

# gerenciar a base
python main.py listar
python main.py deletar --id 3

# 3) gravar a consulta (utilitário) e transcrever
python main.py gravar --segundos 60 --saida consulta.wav
python main.py transcrever --audio consulta.wav --medico Carlos --viz
```

Saídas: `transcricao_consulta.txt`, `transcricao_consulta.json` e (com `--viz`)
`similaridade.png`.

## Módulos

| Arquivo         | Responsabilidade |
|-----------------|------------------|
| `config.py`     | parâmetros, caminhos, `HF_TOKEN` (via `.env`), CPU/int8 |
| `audio.py`      | gravação do microfone (sounddevice, 16 kHz mono) |
| `db.py`         | base SQLite de referências (embedding BLOB + `.wav` opcional) |
| `embeddings.py` | modelo `pyannote/embedding` + embedding por arquivo/array/falante |
| `cadastro.py`   | grava → extrai embedding → persiste no banco |
| `pipeline.py`   | transcrição + alinhamento + diarização + re-segmentação + papéis |
| `saida.py`      | exportação `.txt` / `.json` |
| `viz.py`        | matriz de similaridade (calibração) |
| `main.py`       | CLI ponta a ponta |

## Ambiente

Python 3.13, **CPU** (sem CUDA). Stack validada: whisperx 3.8.6, pyannote.audio 4.0.5,
**numpy 2.5.0** (ver nota em `requirements.txt` — não fazer downgrade para numpy 1.x).

> ⚠️ **Divergência da HANDOFF:** a §3.7 da HANDOFF manda pinar numpy 1.26.4. Aquela lição
> vale para versões antigas de whisperx/pyannote; a stack instalada (whisperx 3.8 +
> pyannote 4.x) usa numpy 2.x e o `requirements.txt` é a fonte de verdade aqui.

> 🎙️ **Gravação pelo microfone** (`gravar`, `cadastrar` sem `--arquivo`) exige a lib de
> sistema PortAudio: `sudo apt install libportaudio2`. Sem ela, os fluxos por arquivo
> (`cadastrar --arquivo`, `transcrever --audio`) continuam funcionando.

## Status

**Implementado e testado (partes sem modelo, via testes de fumaça):**
- Base SQLite de referências: gravar/carregar/listar/deletar, embedding round-trip,
  `.wav` opcional (NULL para paciente).
- `resegmentar_por_falante`: reconstrução de turnos por palavra (contorna o segmento único).
- Exportação `.txt` / `.json`.
- CLI (`main.py`) com `cadastrar`/`listar`/`deletar`/`gravar`/`transcrever`.

**Depende de download dos modelos gated (validar em máquina com acesso HF):** a transcrição
e a identificação de ponta a ponta (`transcrever`) baixam Whisper + pyannote no 1º uso.

**A fazer** (ver HANDOFF §9): testar em áudio real com sobreposição, validar 3+ falantes,
calibrar `SIM_MEDICO_MIN`, avaliar erro em jargão de cardiologia. Streaming é marco futuro
que **muda a arquitetura** (§4.7) — não adaptar o código batch na marra.

## LGPD

Embedding de voz é dado biométrico (categoria especial). Para PACIENTE real, prefira
`--sem-audio` (guarda só o embedding). `data/` e `.env` ficam fora do git. Ver HANDOFF §8.

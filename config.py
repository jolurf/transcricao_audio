"""Parâmetros e caminhos do projeto.

Única fonte de verdade de configuração. Os demais módulos importam daqui.
O HF_TOKEN vem do .env (nunca do código) — ver HANDOFF seção 2.
"""
import os
from dotenv import load_dotenv

BASE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE, ".env"))

HF_TOKEN = os.getenv("HF_TOKEN")
assert HF_TOKEN, "HF_TOKEN ausente — crie um .env com HF_TOKEN=... (ver HANDOFF §2)"

# Modelo e idioma
WHISPER_MODEL = "inesc-id/WhisperLv3-X-PT-All"
IDIOMA        = "pt"

# Execução (Intel iGPU = sem CUDA → CPU). Ver HANDOFF §2 e §3.5.
DEVICE       = "cpu"
COMPUTE_TYPE = "int8"

# Diarização: médico + paciente + até 2 acompanhantes
MIN_SPEAKERS = 2
MAX_SPEAKERS = 4

# Limiares de identificação (CALIBRAR — ver HANDOFF §7).
# Lembrete (lição §3.6): o que importa é o *gap* médico×não-médico, não o valor absoluto.
SIM_MEDICO_MIN = 0.50   # acima disso, um cluster é tratado como médico (une médico dividido)
MARGEM_AMBIGUA = 0.10   # se 2 clusters ficam a < isso da referência, marca ambíguo
DUR_MIN_EMB    = 1.0    # ignora turnos < 1s ao montar o embedding (ruidosos)

# Áudio (WhisperX e pyannote esperam 16 kHz mono)
SAMPLE_RATE = 16000

# Caminhos
DB_PATH    = os.path.join(BASE, "data", "database", "referencias_voz.db")
VOICES_DIR = os.path.join(BASE, "data", "voices")

# Identificar o paciente por enrollment? (senão, heurística por tempo de fala — ver §4.3)
ENROLL_PACIENTE = False

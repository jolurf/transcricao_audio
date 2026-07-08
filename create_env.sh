#!/usr/bin/env bash
# Cria o ambiente do projeto (CPU-only). Ver HANDOFF §2.
set -e

python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows

pip install --upgrade pip
# PyTorch CPU-only (sem CUDA) — a flag --index-url evita puxar dependências CUDA
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Demais dependências nas versões validadas (ver requirements.txt).
# Obs.: NÃO pinar numpy 1.26 aqui — whisperx 3.8 + pyannote 4.x usam numpy 2.x
# (a lição §3.7 da HANDOFF era para versões antigas).
pip install -r requirements.txt

cat <<'MSG'

Pronto. Faltam 2 passos manuais:
  1. Criar o .env na raiz com:  HF_TOKEN=hf_seu_token_aqui
  2. No huggingface.co, logado com esse token, aceitar as condições de uso de:
       - pyannote/embedding
       - pyannote/speaker-diarization-community-1
     (os modelos são gated; sem aceitar, o download falha com 401/403)
MSG

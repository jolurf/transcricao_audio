"""Pipeline batch: áudio → transcrição → diarização → re-segmentação → papéis.

Regra de ouro (lição §3.1): a jusante da diarização, SEMPRE trabalhe com `turnos`
(re-segmentados por palavra), NUNCA com result["segments"]. O checkpoint inesc-id
devolve um único segmento gigante; só as PALAVRAS têm falante/timestamp corretos.
"""
import whisperx
from whisperx.diarize import DiarizationPipeline
from config import (WHISPER_MODEL, IDIOMA, DEVICE, COMPUTE_TYPE, HF_TOKEN,
                    MIN_SPEAKERS, MAX_SPEAKERS, SIM_MEDICO_MIN, MARGEM_AMBIGUA,
                    ENROLL_PACIENTE)
from embeddings import emb_por_falante, _cos
from db import carregar_referencias

# --- modelos carregados UMA vez (cache de módulo — lição §3.3) ---
_model = _model_a = _meta = _diar = None


def carregar_modelos():
    """Carrega (uma vez) Whisper + alinhamento + diarização. Reusa nas chamadas seguintes."""
    global _model, _model_a, _meta, _diar
    if _model is None:
        print("Carregando modelos (uma vez)... pode demorar no 1º uso (download).")
        _model = whisperx.load_model(WHISPER_MODEL, device=DEVICE,
                                     compute_type=COMPUTE_TYPE, language=IDIOMA, task="transcribe")
        _model_a, _meta = whisperx.load_align_model(language_code=IDIOMA, device=DEVICE)
        _diar = DiarizationPipeline(token=HF_TOKEN, device=DEVICE)
    return _model, _model_a, _meta, _diar


def resegmentar_por_falante(result, gap_max=1.0):
    """Re-segmenta por falante a partir das PALAVRAS (contorna o bug do segmento único, §3.1).
    Inicia um novo turno quando muda o falante OU há um silêncio > gap_max entre palavras."""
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
    audio = whisperx.load_audio(audio_path)            # carrega UMA vez e passa o ARRAY (lição §3.2)
    result = model.transcribe(audio, batch_size=8)
    result = whisperx.align(result["segments"], model_a, meta, audio, DEVICE,
                            return_char_alignments=False)
    diarize_segments = diar(audio, min_speakers=MIN_SPEAKERS, max_speakers=MAX_SPEAKERS)
    result = whisperx.assign_word_speakers(diarize_segments, result)
    return resegmentar_por_falante(result)             # SEMPRE retorna turnos, não result


def identificar_papeis(audio_path, turnos, nome_medico=None):
    """Atribui MEDICO / PACIENTE / ACOMPANHANTE_n aos SPEAKER_xx (HANDOFF §4.3/§4.4).

    Médico = cluster mais parecido com a referência + qualquer cluster acima de
    SIM_MEDICO_MIN (cobre o médico dividido em 2 clusters). Os demais são separados
    por eliminação; o paciente sai por enrollment (se ENROLL_PACIENTE) ou heurística.
    """
    centroides, tempo_fala = emb_por_falante(audio_path, turnos)

    refs_m = carregar_referencias(papel="MEDICO", nome=nome_medico)
    if not refs_m:
        raise RuntimeError("Sem referência de MEDICO no banco. Use cadastrar_voz primeiro.")
    # similaridade = melhor match entre TODAS as amostras do médico (lição §3.6 / §4.4)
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
        paciente = max(restantes, key=lambda s: tempo_fala.get(s, 0))  # heurística (§4.3)
        papeis[paciente] = "PACIENTE"
        restantes = [s for s in restantes if s != paciente]

    for i, spk in enumerate(sorted(restantes, key=lambda s: -tempo_fala.get(s, 0)), 1):
        papeis[spk] = f"ACOMPANHANTE_{i}"

    # avisos de qualidade (HANDOFF §6.6 / §7)
    if len(clusters_medico) > 1:
        print(f"[aviso] médico distribuído em {len(clusters_medico)} clusters → unidos.")
    if len(ranking) > 1 and (ranking[0][1] - ranking[1][1]) < MARGEM_AMBIGUA:
        print("[aviso] dois falantes muito próximos da ref. do médico → conferir.")
    if ranking and ranking[0][1] < 0.30:
        print("[aviso] similaridade do médico baixa → referência fraca/curta.")
    if not ENROLL_PACIENTE and restantes:
        print("[aviso] paciente vs acompanhante por heurística (tempo de fala) → conferir.")

    return papeis, sim_medico, tempo_fala

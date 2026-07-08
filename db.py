"""Base de dados de vozes de referência (SQLite).

Decisões de design em HANDOFF §4.5:
- embedding (512-D, ~2 KB) guardado como BLOB no banco → fonte única da verdade.
- áudio cru opcional em data/voices/<uid>.wav → fora do banco (LGPD, §4.6).
- identificador: UUID gerado antes de tudo (nome do .wav + coluna uid UNIQUE).
"""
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
            audio_path TEXT,                 -- caminho do .wav (pode ser NULL — só embedding)
            embedding BLOB NOT NULL          -- vetor 512-D serializado (~2 KB)
        )
    """)
    con.commit()
    return con


def salvar_referencia(nome, papel, embedding, audio=None, sr=SAMPLE_RATE, path=DB_PATH):
    """Salva uma referência. Se `audio` (array) for dado, grava o .wav em data/voices/.
    audio=None → guarda só o embedding (recomendado p/ PACIENTE; ver HANDOFF §4.6/§8)."""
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
    """Carrega referências (com o embedding como np.array). Filtra por papel/nome."""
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
    """Imprime as referências cadastradas (sem carregar os embeddings)."""
    con = _connect(path)
    rows = con.execute(
        "SELECT id, nome, papel, criado_em, dim, audio_path FROM referencias ORDER BY id"
    ).fetchall(); con.close()
    if not rows:
        print("(banco vazio)"); return
    for rid, nome, papel, criado, dim, ap in rows:
        print(f"  #{rid}  {nome:<15} {papel:<14} {criado}  dim={dim}  audio={'sim' if ap else 'não'}")


def deletar_referencia(rid, path=DB_PATH):
    """Remove a referência e, se houver, o .wav associado."""
    con = _connect(path)
    row = con.execute("SELECT audio_path FROM referencias WHERE id = ?", (rid,)).fetchone()
    con.execute("DELETE FROM referencias WHERE id = ?", (rid,))
    con.commit(); con.close()
    if row and row[0] and os.path.exists(row[0]):
        os.remove(row[0])
    print(f"Referência #{rid} removida.")

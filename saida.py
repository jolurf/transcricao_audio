"""Exportação da transcrição rotulada: .txt legível + .json estruturado.

Itera sempre sobre os TURNOS (nunca result["segments"], §3.1) e nunca reusa
o nome `turnos` para outra coisa — usa `turnos_saida` (lição §3.4).
"""
import json


def _mmss(t):
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"


def exportar(turnos, papeis, tempo_fala, audio_path,
             txt_path="transcricao_consulta.txt",
             json_path="transcricao_consulta.json"):
    linhas, turnos_saida = [], []          # nunca reusar o nome `turnos` (lição §3.4)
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

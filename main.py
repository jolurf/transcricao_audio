"""CLI de uso ponta a ponta — transcrição, gravação e base de dados de vozes.

Exemplos:
    # 1) gravar a voz do médico e cadastrar (uma vez)
    python main.py cadastrar --nome Carlos --papel MEDICO --segundos 15

    # cadastrar a partir de um .wav já existente (ex.: gravado no Colab)
    python main.py cadastrar --nome Carlos --papel MEDICO --arquivo embed.wav

    # paciente: só o embedding, sem guardar a voz crua (LGPD, §4.6/§8)
    python main.py cadastrar --nome Maria --papel PACIENTE --sem-audio

    # 2) listar / remover referências
    python main.py listar
    python main.py deletar --id 3

    # 3) apenas gravar um arquivo (utilitário)
    python main.py gravar --segundos 10 --saida consulta.wav

    # 4) transcrever uma consulta (identifica os papéis pela base)
    python main.py transcrever --audio consulta.wav --medico Carlos --viz

Sem argumentos, mostra a ajuda. O fluxo programático equivalente está em
`exemplo_programatico()` no fim deste arquivo (espelha HANDOFF §6.9).
"""
import argparse
import sys


def _cmd_cadastrar(a):
    from cadastro import cadastrar_voz, cadastrar_voz_de_arquivo
    guardar = not a.sem_audio
    if a.arquivo:
        cadastrar_voz_de_arquivo(a.nome, a.papel, a.arquivo, guardar_audio=guardar)
    else:
        cadastrar_voz(a.nome, a.papel, segundos=a.segundos, guardar_audio=guardar)


def _cmd_listar(a):
    from db import listar_referencias
    listar_referencias()


def _cmd_deletar(a):
    from db import deletar_referencia
    deletar_referencia(a.id)


def _cmd_gravar(a):
    from audio import gravar_audio
    gravar_audio(segundos=a.segundos, nome_arquivo=a.saida)


def _cmd_transcrever(a):
    from pipeline import transcrever, identificar_papeis
    from saida import exportar
    turnos = transcrever(a.audio)
    print(f"nº de turnos: {len(turnos)}")
    papeis, sim, tempo = identificar_papeis(a.audio, turnos, nome_medico=a.medico)
    print("Mapa de papéis:", papeis)
    exportar(turnos, papeis, tempo, a.audio, txt_path=a.txt, json_path=a.json)
    if a.viz:
        from viz import matriz_similaridade
        matriz_similaridade(a.audio, turnos, papeis, nome_medico=a.medico,
                            salvar_em="similaridade.png")


def exemplo_programatico():
    """Espelho do uso ponta a ponta da HANDOFF §6.9 (referência, não executado)."""
    from cadastro import cadastrar_voz            # noqa: F401
    from db import listar_referencias             # noqa: F401
    from pipeline import transcrever, identificar_papeis
    from saida import exportar
    # cadastrar_voz("Carlos", "MEDICO", segundos=15); listar_referencias()
    AUDIO = "consulta.wav"
    turnos = transcrever(AUDIO)
    papeis, sim, tempo = identificar_papeis(AUDIO, turnos, nome_medico="Carlos")
    exportar(turnos, papeis, tempo, AUDIO)


def build_parser():
    p = argparse.ArgumentParser(description="Transcrição de consultas + base de vozes.")
    sub = p.add_subparsers(dest="cmd")

    c = sub.add_parser("cadastrar", help="grava/usa um .wav e cadastra a voz no banco")
    c.add_argument("--nome", required=True)
    c.add_argument("--papel", required=True, help="MEDICO, PACIENTE, ACOMPANHANTE_1, ...")
    c.add_argument("--segundos", type=int, default=15)
    c.add_argument("--arquivo", help="cadastra a partir deste .wav em vez de gravar")
    c.add_argument("--sem-audio", action="store_true",
                   help="guarda só o embedding, não a voz crua (recomendado p/ paciente)")
    c.set_defaults(func=_cmd_cadastrar)

    ls = sub.add_parser("listar", help="lista as referências cadastradas")
    ls.set_defaults(func=_cmd_listar)

    d = sub.add_parser("deletar", help="remove uma referência pelo id")
    d.add_argument("--id", type=int, required=True)
    d.set_defaults(func=_cmd_deletar)

    g = sub.add_parser("gravar", help="apenas grava um .wav do microfone")
    g.add_argument("--segundos", type=int, default=15)
    g.add_argument("--saida", required=True)
    g.set_defaults(func=_cmd_gravar)

    t = sub.add_parser("transcrever", help="transcreve uma consulta e rotula os papéis")
    t.add_argument("--audio", required=True)
    t.add_argument("--medico", help="nome do médico cadastrado (se houver vários)")
    t.add_argument("--txt", default="transcricao_consulta.txt")
    t.add_argument("--json", default="transcricao_consulta.json")
    t.add_argument("--viz", action="store_true", help="salva a matriz de similaridade")
    t.set_defaults(func=_cmd_transcrever)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

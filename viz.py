"""Matriz de similaridade de cosseno entre referências do médico e os falantes.

Ferramenta de calibração (HANDOFF §7): permite enxergar o *gap* médico×não-médicos
para escolher SIM_MEDICO_MIN. Usa backend não-interativo se não houver display.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from embeddings import emb_por_falante
from db import carregar_referencias


def matriz_similaridade(audio_path, turnos, papeis, nome_medico=None, salvar_em=None):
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
    plt.tight_layout()
    if salvar_em:
        fig.savefig(salvar_em, dpi=120)
        print(f"Figura salva: {salvar_em}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    return S

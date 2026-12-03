"""Module 4C, étape 1 : mesurer la part de chunks qui sont des références bibliographiques.

On ne modifie rien ici : on lit les chunks déjà indexés dans ChromaDB et on applique
une règle simple (heuristique) pour repérer ceux qui ressemblent à une bibliographie.
"""

import random
import re
from collections import Counter
from pathlib import Path

import chromadb

RACINE = Path(__file__).resolve().parents[2]
DOSSIER_CHROMA = RACINE / "chroma_db"
NOM_COLLECTION = "articles_falsification"

# Marqueurs typiques d'une entrée de bibliographie
MARQUEURS = [
    r"\[\d{1,3}\]",                      # numéro de référence : [12]
    r"\bet al\.",                        # « et al. »
    r"\b(?:19|20)\d{2}\b",               # une année : 2019, 2023
    r"\bpp?\.\s?\d",                     # pages : pp. 733
    r"\b(?:Proceedings|Proc\.|Conference|IEEE|CVPR|ICCV|ECCV|NeurIPS|arXiv|Journal)\b",
]
MOTIF = re.compile("|".join(MARQUEURS))
SEUIL = 1.5  # nombre de marqueurs pour 100 caractères au-delà duquel on parle de référence


def densite_marqueurs(texte):
    """Nombre de marqueurs bibliographiques pour 100 caractères de texte."""
    if not texte:
        return 0.0
    return len(MOTIF.findall(texte)) / (len(texte) / 100)


def est_reference(texte, seuil=SEUIL):
    return densite_marqueurs(texte) >= seuil


if __name__ == "__main__":
    client = chromadb.PersistentClient(path=str(DOSSIER_CHROMA))
    collection = client.get_collection(NOM_COLLECTION)
    donnees = collection.get(include=["documents", "metadatas"])

    chunks = [
        {"id": i, "texte": t, "source": m["source"], "page": m["page"]}
        for i, t, m in zip(donnees["ids"], donnees["documents"], donnees["metadatas"])
    ]
    for c in chunks:
        c["densite"] = densite_marqueurs(c["texte"])

    refs = [c for c in chunks if c["densite"] >= SEUIL]
    print(f"Chunks au total          : {len(chunks)}")
    print(f"Repérés comme références : {len(refs)} ({len(refs) / len(chunks):.1%})")

    print("\nPar article :")
    total_par_source = Counter(c["source"] for c in chunks)
    refs_par_source = Counter(c["source"] for c in refs)
    for source, total in sorted(total_par_source.items()):
        print(f"  {source:<20} {refs_par_source[source]:>4} / {total:<4}")

    # Exemples à relire pour vérifier la règle : 3 au-dessus du seuil, 3 juste en dessous
    random.seed(0)
    juste_dessous = [c for c in chunks if SEUIL * 0.6 <= c["densite"] < SEUIL]
    for titre, groupe in [("REPÉRÉS COMME RÉFÉRENCES", refs), ("JUSTE SOUS LE SEUIL", juste_dessous)]:
        print(f"\n===== {titre} =====")
        for c in random.sample(groupe, min(3, len(groupe))):
            extrait = c["texte"][:200].replace("\n", " ")
            print(f'[{c["id"]}] densité {c["densite"]:.2f} | {extrait}\n')

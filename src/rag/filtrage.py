"""Module 4C, étape 3 : retirer la bibliographie du texte des PDF, avant le découpage en chunks.

Règle validée à l'étape 2 :
- la bibliographie commence à la DERNIÈRE ligne du document qui contient seulement
  « References » ou « Bibliography » ;
- sur cette page, on garde le texte AU-DESSUS du titre (fin de conclusion, par exemple) ;
- toutes les pages suivantes sont vidées.
"""

import re

TITRE_REFERENCES = re.compile(r"^\s*(?:\d+\.?\s*)?(references|bibliography)\s*$", re.IGNORECASE)


def couper_references(textes_pages):
    """Prend la liste des textes bruts des pages (indice 0 = page 1) et renvoie une liste
    de même longueur, où la bibliographie a été retirée.

    On garde le même nombre de pages (les pages vidées deviennent des chaînes vides) pour que
    la numérotation des pages, utilisée dans les métadonnées des chunks, reste exacte.
    """
    position = None  # (indice de page, indice de ligne) du dernier titre trouvé
    for i, texte in enumerate(textes_pages):
        for j, ligne in enumerate(texte.splitlines()):
            if TITRE_REFERENCES.match(ligne):
                position = (i, j)

    if position is None:
        return list(textes_pages)  # pas de bibliographie repérée : on ne touche à rien

    i_titre, j_titre = position
    resultat = list(textes_pages)
    resultat[i_titre] = "\n".join(textes_pages[i_titre].splitlines()[:j_titre])
    for i in range(i_titre + 1, len(resultat)):
        resultat[i] = ""
    return resultat


if __name__ == "__main__":
    # Test sur les 5 PDF : combien de texte est retiré, et où se fait la coupure
    from pathlib import Path

    from pypdf import PdfReader

    dossier = Path(__file__).resolve().parents[2] / "data" / "raw"
    for chemin in sorted(dossier.glob("*.pdf")):
        avant = [p.extract_text() or "" for p in PdfReader(chemin).pages]
        apres = couper_references(avant)
        total_avant = sum(len(t) for t in avant)
        total_apres = sum(len(t) for t in apres)
        derniere = max((i for i, t in enumerate(apres) if t.strip()), default=-1) + 1
        fin = apres[derniere - 1][-120:].replace("\n", " ") if derniere else ""
        print(f"{chemin.name:<20} texte retiré : {1 - total_apres / total_avant:.0%} "
              f"| dernière page gardée : {derniere}/{len(avant)}")
        print(f"{'':<20} se termine par : ...{fin}\n")

"""Module 4C, étape 2 : repérer où commence la section des références dans chaque article,
et s'il existe des annexes après.

On lit directement les PDF (et non les chunks), car le titre « References » est une ligne
à part entière dans le texte brut de la page.
"""

import re
from pathlib import Path

from pypdf import PdfReader

RACINE = Path(__file__).resolve().parents[2]
DOSSIER_PDF = RACINE / "data" / "raw"

# Une ligne qui contient seulement le titre (avec éventuellement un numéro de section devant)
TITRE_REFERENCES = re.compile(r"^\s*(?:\d+\.?\s*)?(references|bibliography)\s*$", re.IGNORECASE)
TITRE_ANNEXE = re.compile(
    r"^\s*(?:[A-Z]\.?\s*|\d+\.?\s*)?(appendix|appendices|supplementary material)\b", re.IGNORECASE
)


def analyser(chemin_pdf):
    """Renvoie le nombre de pages, toutes les pages où une ligne « References » apparaît seule,
    la page retenue (la DERNIÈRE de ces pages) et les annexes possibles après elle."""
    lecteur = PdfReader(chemin_pdf)
    pages_titre, lignes_par_page = [], {}
    for num_page, page in enumerate(lecteur.pages, start=1):
        lignes = (page.extract_text() or "").splitlines()
        lignes_par_page[num_page] = lignes
        if any(TITRE_REFERENCES.match(l) for l in lignes):
            pages_titre.append(num_page)

    page_refs = pages_titre[-1] if pages_titre else None
    annexes = []
    if page_refs is not None:
        for num_page in range(page_refs + 1, len(lecteur.pages) + 1):
            for l in lignes_par_page[num_page]:
                if TITRE_ANNEXE.match(l):
                    annexes.append((num_page, l.strip()[:60]))
    return len(lecteur.pages), pages_titre, page_refs, annexes


if __name__ == "__main__":
    for chemin in sorted(DOSSIER_PDF.glob("*.pdf")):
        nb_pages, pages_titre, page_refs, annexes = analyser(chemin)
        position = page_refs / nb_pages if page_refs else 0
        alerte = "  <-- À VÉRIFIER : avant la seconde moitié du document" if page_refs and position < 0.5 else ""
        print(f"{chemin.name:<20} {nb_pages:>3} pages | titre trouvé en pages {pages_titre} "
              f"| retenue : {page_refs} ({position:.0%} du document){alerte}")
        for num_page, ligne in annexes:
            print(f"{'':<20}       annexe possible p.{num_page} : {ligne}")

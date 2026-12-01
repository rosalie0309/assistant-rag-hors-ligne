"""Module 3 : recherche sémantique dans la base ChromaDB."""
import sys

import chromadb
from sentence_transformers import SentenceTransformer

MODELE = "sentence-transformers/all-MiniLM-L6-v2"
DOSSIER_BASE = "chroma_db"
NOM_COLLECTION = "articles_falsification"

_modele = SentenceTransformer(MODELE)
_collection = chromadb.PersistentClient(path=DOSSIER_BASE).get_collection(NOM_COLLECTION)


def rechercher(question: str, k: int = 5) -> list[dict]:
    """Renvoie les k morceaux les plus proches de la question, du plus proche au moins proche."""
    vecteur = _modele.encode(question, normalize_embeddings=True).tolist()
    res = _collection.query(query_embeddings=[vecteur], n_results=k)
    return [
        {
            "id": res["ids"][0][i],
            "texte": res["documents"][0][i],
            "source": res["metadatas"][0][i]["source"],
            "page": res["metadatas"][0][i]["page"],
            "similarite": 1 - res["distances"][0][i],
        }
        for i in range(len(res["ids"][0]))
    ]


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "How does TruFor detect image forgeries?"
    print(f"Question : {question}\n")
    for rang, r in enumerate(rechercher(question), start=1):
        print(f"{rang}. similarité {r['similarite']:.3f} | {r['source']} page {r['page']}")
        print(f"   {r['texte'][:250]}...\n")
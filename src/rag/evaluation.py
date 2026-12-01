"""Évaluation de la recherche : recall@k et MRR sur data/eval/questions.jsonl."""

import json
from pathlib import Path

from src.rag.recherche import rechercher

RACINE = Path(__file__).resolve().parents[2]
FICHIER_QUESTIONS = RACINE / "data" / "eval" / "questions.jsonl"
K = 5


def charger_questions(chemin):
    """Lit le fichier JSONL : une question (dict) par ligne."""
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f if ligne.strip()]


def est_pertinent(chunk, attendu):
    """Un chunk est pertinent s'il correspond à l'une des réponses valides :
    bon article ET une des bonnes pages de cet article."""
    return any(
        chunk["source"] == rep["source"] and chunk["page"] in rep["pages"]
        for rep in attendu["reponses"]
    )


def rang_premier_pertinent(resultats, attendu):
    """Rang (à partir de 1) du premier chunk pertinent, ou None s'il n'y en a pas."""
    for rang, chunk in enumerate(resultats, start=1):
        if est_pertinent(chunk, attendu):
            return rang
    return None


def evaluer(questions, k=K):
    details = []
    for q in questions:
        resultats = rechercher(q["question"], k=k)
        rang = rang_premier_pertinent(resultats, q)
        details.append({
            "question": q["question"],
            "rang": rang,
            "trouve": rang is not None,
            "reciproque": 1 / rang if rang else 0.0,
            "top1": f'{resultats[0]["source"]} p.{resultats[0]["page"]}',
        })
    recall = sum(d["trouve"] for d in details) / len(details)
    mrr = sum(d["reciproque"] for d in details) / len(details)
    return recall, mrr, details


if __name__ == "__main__":
    questions = charger_questions(FICHIER_QUESTIONS)
    recall, mrr, details = evaluer(questions)

    for i, d in enumerate(details, start=1):
        rang = d["rang"] if d["rang"] else "-"
        print(f'{i:>2}. rang {rang:>2} | top 1 : {d["top1"]:<24} | {d["question"][:60]}')

    print(f"\nRecall@{K} : {recall:.2f}")
    print(f"MRR       : {mrr:.2f}")

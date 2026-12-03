# Assistant RAG hors ligne sur des articles scientifiques

Assistant de questions-réponses qui s'appuie sur un corpus d'articles scientifiques (détection de falsification d'images et de deepfakes) et fonctionne entièrement en local : aucune donnée ne quitte la machine.

**Chaîne :** extraction du texte des PDF (pypdf), retrait des bibliographies, découpage en chunks limités en tokens, plongements `all-MiniLM-L6-v2` (Sentence Transformers), base vectorielle ChromaDB, modèle de langage local `qwen2.5:3b` via Ollama.

**Objectif :** des réponses qui citent leurs sources, et une évaluation mesurée de chaque étape plutôt qu'au jugé.

## Évaluation de la recherche (module 4)

### Jeu d'évaluation

Le fichier `data/eval/questions.jsonl` contient 10 questions annotées à la main. Chaque question indique les réponses valides : l'article et les pages où se trouve l'information.

```json
{"question": "What are the three typical kinds of image edits that forensic tools try to detect?",
 "reponses": [{"source": "2112.08935v3.pdf", "pages": [1]},
              {"source": "2402.02089v1.pdf", "pages": [9]}]}
```

Un chunk est **pertinent** s'il vient de l'un des articles attendus et de l'une des pages indiquées pour cet article. Une question peut avoir plusieurs réponses valides, car un même sujet est souvent traité dans plusieurs articles.

### Métriques

- **Recall@5** : part des questions pour lesquelles au moins un chunk pertinent figure parmi les 5 premiers résultats. Elle indique si le modèle de langage aura la bonne information dans son contexte.
- **MRR (Mean Reciprocal Rank)** : moyenne de 1/rang du premier chunk pertinent (0 s'il est absent). Elle indique si la bonne information arrive en tête.

### Lancer l'évaluation

```bash
python -m src.rag.evaluation
```

### Résultats

Configuration commune : chunks de 800 caractères avec 150 caractères de chevauchement (250 tokens maximum), modèle d'embedding `all-MiniLM-L6-v2`, ChromaDB avec distance cosinus.

| Version | Chunks | Recall@5 | MRR |
|---|---|---|---|
| Baseline | 1 063 | **0,90** | **0,47** |
| Sans bibliographie (module 4C) | 720 | **0,90** | **0,51** |

| # | Question | Rang baseline | Rang sans bibliographie |
|---|---|---|---|
| 1 | How does TruFor detect image forgeries? | 2 | 2 |
| 2 | Why do deep networks fail to generalize to new manipulation datasets? | 1 | 1 |
| 3 | Which datasets are used to evaluate deepfake detection? | 2 | **1** |
| 4 | What are the three typical kinds of image edits that forensic tools try to detect? | 4 | 4 |
| 5 | How robust are manipulation detectors when an altered picture is captured again with a screen capture tool? | non trouvé | non trouvé |
| 6 | How does TruFor learn its camera noise fingerprint without labeled fake images? | 2 | 2 |
| 7 | Is there a tampering dataset built to test robustness to images shared on social media? | 5 | 5 |
| 8 | What distinguishes spreading false content on purpose from spreading it unintentionally? | 1 | 1 |
| 9 | What is the goal of anti-forensic methods applied to videos? | 2 | 3 |
| 10 | How have the generative techniques behind deepfakes evolved over time? | 4 | **3** |

Le recall est bon, mais le MRR reste faible : la bonne information est souvent trouvée, rarement en première position.

### Analyse d'erreurs (baseline)

Les chunks classés en tête ont été relus et classés en quatre catégories : référence bibliographique, légende ou tableau aplati, vraie réponse à un autre endroit que celui annoté, hors sujet.

| Problème | Questions touchées | Traitement |
|---|---|---|
| Références bibliographiques classées en tête (titres d'articles très denses en mots-clés) | Q1, Q3, et des rangs perdus sur d'autres questions | Traité au module 4C |
| Erreur d'annotation : la réponse existait aussi dans un autre article | Q4 | Corrigée (recall de 0,80 à 0,90 sans modifier le système) |
| Filigrane arXiv et mots coupés au changement de page | Plusieurs chunks | À traiter : nettoyage à l'ingestion |
| Décalage de vocabulaire entre la question et l'article (paraphrase contre terme technique) | Q5 | Plus tard : modèle d'embedding plus puissant, reformulation de la requête ou reranker |

## Retrait des bibliographies (module 4C)

### Problème

Les références bibliographiques arrivaient souvent en tête des résultats. Un titre d'article est un concentré de mots-clés, sans phrase explicative autour : son embedding est très proche des questions, alors qu'il ne contient aucune réponse.

### Approche 1, abandonnée : densité de marqueurs

Compter les marqueurs typiques d'une référence (`[12]`, « et al. », années, « pp. », noms de conférences) pour 100 caractères, puis appliquer un seuil (`src/rag/analyse_references.py`).

| Seuil | Chunks repérés | Problème observé |
|---|---|---|
| 2,0 | 154 (14,5 %) | des références ratées (longues listes d'auteurs qui diluent la densité) |
| 1,5 | 323 (30,4 %) | des faux positifs, dont le tableau de datasets qui contient la réponse de la Q7 |

Un tableau qui cite ses sources ressemble trop, en surface, à une bibliographie. Supprimer un chunk utile étant irréversible, cette approche a été abandonnée.

### Approche 2, retenue : position dans le document

La bibliographie commence à la **dernière** ligne du document qui contient seulement « References » ou « Bibliography » (`src/rag/trouver_references.py` pour le diagnostic). Sur cette page, le texte au-dessus du titre est conservé (fin de conclusion), et les pages suivantes sont vidées. Le filtre est appliqué sur le texte brut, avant le nettoyage qui supprime les retours à la ligne.

Prendre la *dernière* occurrence est nécessaire : dans 2402.02089v1, le mot « references » apparaît seul sur une ligne dès la page 5, dans une cellule de tableau (« Cited by ~ 164 references »).

Part du texte retirée : de 14 % à 43 % selon l'article (les deux articles de synthèse ont les bibliographies les plus longues). Au total, 343 chunks sur 1 063 (32 %).

Code : `src/rag/filtrage.py` (testable seul avec `python -m src.rag.filtrage`), appelé dans `src/rag/ingestion.py`.

### Effet sur l'évaluation

Le MRR passe de 0,47 à 0,51 : la Q3 passe du rang 2 au rang 1, la Q10 du rang 4 au rang 3. Le recall@5 reste à 0,90 (la Q5 échoue pour une autre raison : le décalage de vocabulaire).

### Points ouverts

- **Q9** (rang 2 à 3) : un paragraphe de conclusion sur l'anti-forensique vidéo (page 28 de 2402.02089v1), autrefois mélangé à la bibliographie, forme maintenant un chunk propre et passe devant. C'est probablement une réponse valide non annotée, à vérifier.
- **Q1** : le chunk classé premier vient toujours de la page 12 de TruFor, mais ce n'est plus une référence. Son contenu reste à analyser.

## Enseignements

- **Vérifier le jeu d'évaluation avant de modifier le système.** Une erreur d'annotation faussait le recall de 10 points.
- **Vérifier une heuristique sur des exemples avant de l'appliquer.** La règle de densité aurait supprimé la réponse de la Q7, et la première version de la règle de position aurait supprimé 44 pages d'un article.
- **Le score de similarité est un signal de confiance.** Pour la Q5 (échec), le meilleur score était de 0,60, contre environ 0,70 pour les questions réussies. Ce signal pourra servir à refuser de répondre hors du corpus.
- **Une seule modification à la fois**, mesurée avec la même évaluation, pour savoir ce qui produit réellement un gain.

## Prochaines étapes

1. Vérifier les rangs 1 de la Q9 et de la Q1 (annotation à compléter ou vrai échec).
2. Nettoyer le filigrane arXiv et recoller les mots coupés au changement de page.
3. Traiter le décalage de vocabulaire (Q5).

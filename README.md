# Assistant RAG hors ligne sur des articles scientifiques

Assistant de questions-réponses qui s'appuie sur un corpus d'articles scientifiques (détection de falsification d'images et de deepfakes) et fonctionne entièrement en local : aucune donnée ne quitte la machine.

**Chaîne :** extraction du texte des PDF (pypdf), découpage en chunks limités en tokens, plongements `all-MiniLM-L6-v2` (Sentence Transformers), base vectorielle ChromaDB, modèle de langage local `qwen2.5:3b` via Ollama.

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

### Résultats de référence (baseline)

Configuration : chunks de 800 caractères avec 150 caractères de chevauchement (250 tokens maximum), modèle d'embedding `all-MiniLM-L6-v2`, ChromaDB avec distance cosinus.

| Métrique | Score |
|---|---|
| Recall@5 | **0,90** |
| MRR | **0,47** |

| # | Question | Rang du 1er chunk pertinent |
|---|---|---|
| 1 | How does TruFor detect image forgeries? | 2 |
| 2 | Why do deep networks fail to generalize to new manipulation datasets? | 1 |
| 3 | Which datasets are used to evaluate deepfake detection? | 2 |
| 4 | What are the three typical kinds of image edits that forensic tools try to detect? | 4 |
| 5 | How robust are manipulation detectors when an altered picture is captured again with a screen capture tool? | non trouvé |
| 6 | How does TruFor learn its camera noise fingerprint without labeled fake images? | 2 |
| 7 | Is there a tampering dataset built to test robustness to images shared on social media? | 5 |
| 8 | What distinguishes spreading false content on purpose from spreading it unintentionally? | 1 |
| 9 | What is the goal of anti-forensic methods applied to videos? | 2 |
| 10 | How have the generative techniques behind deepfakes evolved over time? | 4 |

Le recall est bon, mais le MRR est faible : la bonne information est souvent trouvée, rarement en première position.

### Analyse d'erreurs

Les chunks classés en tête ont été relus et classés en quatre catégories : référence bibliographique, légende ou tableau aplati, vraie réponse à un autre endroit que celui annoté, hors sujet.

| Problème | Questions touchées | Traitement |
|---|---|---|
| Références bibliographiques classées en tête (titres d'articles très denses en mots-clés) | Q1, Q3, et des rangs perdus sur d'autres questions | Module 4C : filtrage des références |
| Erreur d'annotation : la réponse existait aussi dans un autre article | Q4 | Corrigée (recall de 0,80 à 0,90 sans modifier le système) |
| Filigrane arXiv et mots coupés au changement de page | Plusieurs chunks | Module 4C : nettoyage à l'ingestion |
| Décalage de vocabulaire entre la question et l'article (paraphrase contre terme technique) | Q5 | Plus tard : modèle d'embedding plus puissant, reformulation de la requête ou reranker |

### Enseignements

- **Vérifier le jeu d'évaluation avant de modifier le système.** Une erreur d'annotation faussait le recall de 10 points.
- **Le score de similarité est un signal de confiance.** Pour la Q5 (échec), le meilleur score était de 0,60, contre environ 0,70 pour les questions réussies. Ce signal pourra servir à refuser de répondre hors du corpus.
- **Une seule modification à la fois**, mesurée avec la même évaluation, pour savoir ce qui produit réellement un gain.

### Prochaine étape (module 4C)

Mesurer la part de chunks issus des bibliographies, les filtrer à l'ingestion, nettoyer le filigrane arXiv, réindexer, puis comparer le recall@5 et le MRR à cette baseline.
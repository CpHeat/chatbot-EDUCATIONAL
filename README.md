# Chatbot RAG — Référentiel RNCP « Développeur en Intelligence Artificielle »

Assistant conversationnel local (sans API tierce) qui répond à des
questions sur le référentiel RNCP 37827 et qui analyse la couverture
des compétences RNCP par un projet décrit en langage naturel.

## Contexte et problème résolu

Chez **Simplon**, formateurs et apprenants des promos « Développeur IA »
doivent répondre régulièrement à la même question :

> « Est-ce que mon projet couvre bien les compétences du référentiel RNCP Dev IA ? »

Aujourd'hui, répondre à cette question demande de relire manuellement
un PDF de 40+ pages et de comparer avec ce que le projet implémente.
C'est long, subjectif, et souvent fait à la dernière minute avant la
soutenance.

Cet outil automatise ce travail. Deux modes complémentaires :

1. **Q&R sur le référentiel** — multi-tours avec mémoire conversationnelle
   (« Et le bloc 3 ? » est compris).
2. **Analyse de projet RNCP** — l'utilisateur décrit son projet en
   langage naturel (technos, fonctionnalités, livrables) et reçoit un
   rapport structuré : compétences C1-C21 couvertes (avec extrait du
   référentiel + justification), compétences manquantes,
   recommandations.

Toute la solution tourne **en local** (Ollama + sentence-transformers)
sans aucun appel API payant.

## Architecture RAG

```
                ┌─────────────────────────────────────────┐
                │          Phase 1 : INGESTION            │
                │      (one-shot, run_ingestion.py)       │
                └─────────────────────────────────────────┘

  ┌────────┐    ┌──────────┐    ┌──────────┐    ┌──────────────┐
  │  PDF   │ -> │  Loader  │ -> │  Filter  │ -> │   Splitter   │
  │(rncp)  │    │PyMuPDF   │    │ pages    │    │ token-aware  │
  └────────┘    │1 doc/page│    │ 4-13,    │    │ 200/30 toks  │
                └──────────┘    │ 18-36    │    └──────┬───────┘
                                └──────────┘           │
                                                       v
                                                ┌──────────────┐
                                                │  Embeddings  │
                                                │ all-MiniLM-  │
                                                │   L6-v2      │
                                                └──────┬───────┘
                                                       v
                                                ┌──────────────┐
                                                │ Chroma DB    │
                                                │ persistant   │
                                                │ (./chroma_db)│
                                                └──────────────┘

                ┌─────────────────────────────────────────┐
                │     Phase 2 : QUERY (à chaque message)  │
                │            via Chainlit / CLI           │
                └─────────────────────────────────────────┘

  ┌──────────┐  ┌─────────────┐  ┌──────────┐  ┌──────────────┐
  │ Question │->│ Reformule   │->│ Retriever│->│   Prompt     │
  │  user    │  │ standalone  │  │   MMR    │  │  ChatOllama  │
  │          │  │ (si memory) │  │  k=6     │  │  qwen2.5:3b  │
  └──────────┘  └─────────────┘  │  λ=0.5   │  │   stream     │
                                 └──────────┘  └──────┬───────┘
                                                       v
                                                ┌──────────────┐
                                                │ Réponse +    │
                                                │ pages PDF    │
                                                │ cliquables   │
                                                └──────────────┘
```

Quatre étapes RAG canoniques (Load → Split → Embed → Store), retriever
**MMR** (Maximum Marginal Relevance) pour favoriser la diversité des
chunks remontés, mémoire history-aware avec reformulation
auto-suffisante de la question avant le retrieve.

## Stack technique

| Brique | Choix |
|---|---|
| Parser PDF | `pymupdf` via `PyMuPDFLoader` (extraction d'espaces fiable, contrairement à `pypdf` sur certains PDFs) |
| Chunking | `RecursiveCharacterTextSplitter.from_huggingface_tokenizer` — taille mesurée en **tokens** du modèle d'embedding |
| Modèle d'embedding | `sentence-transformers/all-MiniLM-L6-v2` — local, gratuit, 384 dim, fenêtre 256 tokens |
| Vector store | **Chroma** persistant sur disque |
| Retriever | **MMR** (top_k=6, fetch_k=20, λ=0.5) |
| LLM | `qwen2.5:3b` via **Ollama** (local, CPU) |
| Orchestration | **LangChain** LCEL (`retriever \| prompt \| llm \| parser`) |
| UI | **Chainlit** (streaming + pages PDF cliquables en panneau latéral) |
| Configuration | Pydantic Settings + `.env` |
| Gestion deps | `uv` + `pyproject.toml` |
| Conteneurisation | Dockerfile + docker-compose (Ollama externe via `host.docker.internal`) |

> **Note sur l'UI** : le brief Simplon mentionnait Gradio. Chainlit a
> été choisi à la place pour ses primitives natives (streaming token
> par token, `cl.Pdf` cliquable en panneau latéral, `ChatProfile` pour
> les modes). L'API `RagPipeline` (cf. `src/rag/chain.py`) est
> agnostique et réutilisable depuis Gradio sans changement.

## Mise en route

### Prérequis

- Python ≥ 3.12
- [`uv`](https://docs.astral.sh/uv/) installé
- [Ollama](https://ollama.com/) installé + modèle pull :
  ```bash
  ollama pull qwen2.5:3b
  ```

### Installation

```bash
uv sync
```

Crée un venv `.venv` et installe toutes les dépendances depuis `pyproject.toml`
(torch CPU-only, sentence-transformers, langchain-*, chainlit, etc.).

### Configuration (optionnel)

Toutes les valeurs ont des défauts sensés. Pour les surcharger :

```bash
cp .env.example .env
# puis éditer .env (modèle, top_k, max_history_turns, etc.)
```

### Lancer l'ingestion (1 fois)

Place les PDF à ingérer dans `data/`, puis :

```bash
uv run python -m src.ingestion.run_ingestion
```

Le pipeline charge les PDF, filtre les pages (selon `PDF_PAGE_RANGES_TO_KEEP`),
les découpe en chunks bornés en tokens, calcule les embeddings localement et
persiste l'index dans `./chroma_db/`. Au premier run, le modèle
d'embedding (~80 Mo) est téléchargé dans le cache HuggingFace.

### Lancer le chatbot

**UI web (recommandé) :**

```bash
uv run chainlit run app_chainlit.py
```

Ouvre [http://localhost:8000](http://localhost:8000). Au démarrage,
choisis ton mode :

- **Q&R Référentiel** : questions multi-tours sur le RNCP
- **Analyse de projet RNCP** : description de projet → rapport de couverture

Les pages PDF utilisées comme source s'ouvrent dans un panneau latéral
cliquable.

**CLI alternative :**

```bash
uv run python -m src.chat_cli
```

Mode Q&R uniquement, sans mémoire (pour debug/scripting).

## Lancement via Docker

Container Chainlit + Ollama externe (sur l'host) + volumes pour `data/`
et `chroma_db/`.

### Pré-requis host

1. **Ollama installé + modèle pull** :
   ```bash
   ollama pull qwen2.5:3b
   ```

2. **Ollama doit écouter sur `0.0.0.0`** (pas seulement localhost) pour
   être joignable depuis le container :
   ```bash
   sudo systemctl edit ollama
   ```
   Ajouter :
   ```ini
   [Service]
   Environment="OLLAMA_HOST=0.0.0.0"
   ```
   Puis `sudo systemctl restart ollama`.

3. **Index Chroma déjà généré** côté host (`uv run python -m
   src.ingestion.run_ingestion`).

### Build & run

```bash
docker compose up --build
```

Puis ouvre [http://localhost:8000](http://localhost:8000).

### Notes

- Le modèle d'embedding HF (~80 Mo) est pré-téléchargé au build →
  cold start rapide, fonctionne offline ensuite.
- Image **~4,2 Go** (torch CPU + sentence-transformers + chromadb +
  chainlit). Pas de stack CUDA inutile (forcé via `pytorch-cpu` dans
  `pyproject.toml`).
- `data/` monté en lecture seule, `chroma_db/` en lecture/écriture.
- Sur Linux, `host.docker.internal` est ajouté via
  `extra_hosts: host-gateway` dans `docker-compose.yml`.

## Démonstration

Voir le dossier [`examples/`](./examples/) :

- **`questions_qa.md`** — 5 questions à poser en mode Q&R Référentiel
  (factuelles, suivi avec pronom, hors-référentiel, vague).
- **`projet_complet.txt`** — description riche d'un projet ML production
  (FastAPI + PyTorch + Docker + GitHub Actions + MLflow + monitoring).
  Couverture attendue : ~10 compétences.
- **`projet_basique.txt`** — POC notebook + script Python.
  Couverture attendue : partielle, manques explicites côté MLOps.
- **`projet_vague.txt`** — description floue volontairement.
  Comportement attendu : le bot signale l'imprécision plutôt que d'inventer.

## Structure

```
chatbot-EDUCATIONAL/
├── data/                       # PDF source à ingérer
├── chroma_db/                  # Index vectoriel persistant (gitignoré)
├── app_chainlit.py             # Point d'entrée UI web (Chainlit)
├── chainlit.md                 # Page d'accueil de l'UI Chainlit
├── Dockerfile                  # Image runtime (Python 3.12-slim + uv + modèle HF pré-cached, torch CPU)
├── docker-compose.yml          # Stack avec Ollama externe + volumes
├── examples/                   # Jeu de démo : questions Q&R + projets pour mode analyse
├── src/
│   ├── config.py               # Pydantic Settings — toutes les valeurs paramétrables
│   ├── chat_cli.py             # CLI interactive (point d'entrée chatbot)
│   ├── ingestion/
│   │   ├── pdf_loader.py       # PDF → Documents LangChain
│   │   ├── page_range_filter.py# Filtre optionnel de pages à garder
│   │   ├── chunker.py          # Documents → chunks token-aware
│   │   ├── embedder.py         # chunks → embeddings → Chroma
│   │   └── run_ingestion.py    # Orchestrateur ingestion (CLI)
│   └── rag/
│       ├── retriever.py        # Charge Chroma + retriever (similarity ou MMR)
│       ├── prompt.py           # ChatPromptTemplate Q&R + reformulation + analyse projet
│       ├── llm.py              # Factory ChatOllama (avec num_predict + repeat_penalty)
│       └── chain.py            # Chaîne LCEL + RagPipeline (API réutilisable UI)
├── .env.example
├── pyproject.toml
└── README.md
```

## Auteur

[**Charles** (`@CpHeat`)](https://github.com/CpHeat) — projet pédagogique
réalisé dans le cadre de la formation Simplon « Développeur en
Intelligence Artificielle ».

# syntax=docker/dockerfile:1.7
# ----------------------------------------------------------------------------
# Image Docker pour le chatbot RAG.
#
# Stratégie : single-stage, Python 3.12-slim, gestion des deps via uv.
# Le modèle d'embedding HuggingFace (~80 Mo) est PRÉ-TÉLÉCHARGÉ au build
# dans le cache HF de l'image, ce qui évite un download au 1er démarrage
# et permet de tourner offline.
#
# Hypothèses runtime (à respecter via docker-compose.yml + setup host) :
#   - Ollama tourne sur l'HOST (pas dans le container) et est joignable
#     via http://host.docker.internal:11434 (entry ajoutée dans
#     docker-compose.yml via `extra_hosts: host-gateway`).
#   - Le PDF source et la base Chroma sont MONTÉS en volume depuis l'host
#     (pas copiés dans l'image) — voir README section Docker.
# ----------------------------------------------------------------------------

FROM python:3.12-slim-bookworm AS runtime

# Empêche Python d'écrire des .pyc (inutiles dans un container immuable)
# et active le buffering stdout/stderr non-buffered (logs immédiats).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # uv : on autorise les warnings mais on évite les prompts interactifs
    UV_LINK_MODE=copy

# Dépendances système nécessaires :
#   - build-essential / curl : pour pip install de certaines libs (chromadb sqlite3)
#   - libgomp1 : runtime OpenMP requis par torch CPU
# `apt-get clean && rm -rf /var/lib/apt/lists/*` : réduit la taille de l'image.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        curl \
        libgomp1 \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/*

# Installation de uv depuis les releases officielles Astral (image officielle
# `ghcr.io/astral-sh/uv` également viable, mais on garde python:slim pour
# rester sur une base minimale et explicite).
COPY --from=ghcr.io/astral-sh/uv:0.10.10 /uv /usr/local/bin/uv

WORKDIR /app

# ----------------------------------------------------------------------------
# Couche 1 : déps Python (cachée tant que pyproject.toml/uv.lock ne change pas)
# ----------------------------------------------------------------------------
COPY pyproject.toml uv.lock ./
# `--frozen` : refuse de toucher au lockfile (build reproductible).
# `--no-install-project` : on installe uniquement les deps, pas le projet
# lui-même (qui sera copié à la couche suivante).
RUN uv sync --frozen --no-install-project

# ----------------------------------------------------------------------------
# Couche 2 : code source du projet
# ----------------------------------------------------------------------------
COPY src/ ./src/
# README.md est requis par pyproject.toml (`readme = "README.md"`) lors
# du build du package — sinon hatchling échoue.
COPY app_chainlit.py chainlit.md README.md ./
# Installation finale du projet (en mode editable via uv pour garder
# l'import `from src.xxx` fonctionnel).
RUN uv sync --frozen

# ----------------------------------------------------------------------------
# Couche 3 : pré-téléchargement du modèle d'embedding HuggingFace
# ----------------------------------------------------------------------------
# Sans ça, le 1er démarrage du container téléchargerait le modèle (~80 Mo)
# depuis HF Hub — incompatible avec un environnement sans réseau, et
# ajoute du temps de cold start.
# Le cache HF par défaut est `~/.cache/huggingface`, qu'on déplace dans
# `/opt/hf-cache` pour qu'il soit accessible quel que soit l'utilisateur runtime.
ENV HF_HOME=/opt/hf-cache
RUN mkdir -p ${HF_HOME} \
 && uv run python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
print('Embedding model cached at:', '${HF_HOME}')"

# ----------------------------------------------------------------------------
# Runtime
# ----------------------------------------------------------------------------
# Chainlit écoute par défaut sur 127.0.0.1 — il faut --host 0.0.0.0 pour
# que le port soit joignable depuis l'extérieur du container.
EXPOSE 8000
CMD ["uv", "run", "chainlit", "run", "app_chainlit.py", \
     "--headless", "--host", "0.0.0.0", "--port", "8000"]

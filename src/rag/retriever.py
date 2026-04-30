"""
Composant 1 de la chaîne RAG : le RETRIEVER.

Charge la base Chroma persistante (créée par le pipeline d'ingestion) et
expose un retriever LangChain qui, pour une question donnée, renvoie les
chunks les plus pertinents.

Deux stratégies de recherche sont supportées (configurable) :

1. **`similarity`** — top-k pure cosine. Simple et rapide, mais peut
   remonter plusieurs chunks quasi-identiques (problème classique sur
   les PDF avec sections répétées).

2. **`mmr`** (Maximum Marginal Relevance) — MMR récupère d'abord
   `fetch_k` candidats par similarity, puis sélectionne `top_k` chunks
   en pénalisant la similarité ENTRE chunks remontés. Résultat : un
   set plus diversifié, ce qui couvre mieux la question.

Le retriever est un objet `Runnable` LangChain : il s'utilise dans une
chaîne LCEL via le pipe `|` (cf. `chain.py`).
"""

from pathlib import Path
from typing import Any, Literal

from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever

from src.ingestion.embedder import build_local_huggingface_embedding_model


def load_persistent_chroma_vector_store(
    chroma_persist_directory: Path,
    chroma_collection_name: str,
    embedding_model_name: str,
) -> Chroma:
    """
    Charge en lecture la base Chroma persistante créée par l'ingestion.

    Important : on doit passer le MÊME `embedding_model_name` qu'à
    l'ingestion. Sinon les requêtes seraient embeddées dans un autre
    espace vectoriel que les chunks indexés et la similarity search
    renverrait du bruit.

    Args:
        chroma_persist_directory: dossier sur disque où Chroma a persisté.
            Doit avoir été créé par `run_ingestion.py`.
        chroma_collection_name: nom de la collection Chroma cible.
        embedding_model_name: identifiant HuggingFace du modèle d'embedding
            utilisé à l'ingestion.

    Returns:
        Chroma: instance de vectorstore prête à être interrogée.

    Raises:
        FileNotFoundError: si le dossier de persistance n'existe pas
            (ingestion jamais lancée).
    """
    # Échec explicite si l'ingestion n'a jamais été lancée : message
    # actionnable pour l'utilisateur plutôt qu'un crash bizarre plus tard.
    if not chroma_persist_directory.exists():
        raise FileNotFoundError(
            f"Base Chroma introuvable dans {chroma_persist_directory}. "
            f"Lance d'abord l'ingestion : "
            f"`uv run python -m src.ingestion.run_ingestion`"
        )

    # Le modèle d'embedding doit être identique à celui de l'ingestion :
    # on le réinstancie ici (sentence-transformers réutilisera le cache local).
    embedding_model = build_local_huggingface_embedding_model(
        embedding_model_name=embedding_model_name,
    )

    # Réouvre la collection existante. Chroma ne re-vectorise rien,
    # il lit juste les embeddings déjà persistés sur disque.
    return Chroma(
        collection_name=chroma_collection_name,
        embedding_function=embedding_model,
        persist_directory=str(chroma_persist_directory),
    )


def build_configurable_chroma_retriever(
    chroma_vector_store: Chroma,
    retriever_search_strategy: Literal["similarity", "mmr"],
    retriever_top_k: int,
    retriever_fetch_k_before_mmr: int,
    retriever_mmr_lambda: float,
) -> VectorStoreRetriever:
    """
    Construit un retriever Chroma selon la stratégie de recherche choisie.

    Le retriever est un `Runnable` : il s'invoque avec une question (str)
    et retourne une liste de `Document`s. Il s'intègre directement dans
    une chaîne LCEL via le pipe `|`.

    Args:
        chroma_vector_store: vectorstore Chroma déjà chargé.
        retriever_search_strategy: 'similarity' (cosine top-k) ou 'mmr'.
        retriever_top_k: nombre de chunks finalement remontés.
        retriever_fetch_k_before_mmr: [MMR uniquement] nombre de chunks
            candidats récupérés avant le ré-ordonnancement MMR. Ignoré
            si la stratégie est 'similarity'.
        retriever_mmr_lambda: [MMR uniquement] balance pertinence/diversité.
            0.0 = diversité max, 1.0 = pertinence max. Ignoré si
            la stratégie est 'similarity'.

    Returns:
        VectorStoreRetriever: retriever prêt à être plugué dans la chaîne.
    """
    # On construit le dict `search_kwargs` en fonction de la stratégie :
    # MMR a besoin de `fetch_k` et `lambda_mult` en plus de `k`.
    search_kwargs: dict[str, Any] = {"k": retriever_top_k}
    if retriever_search_strategy == "mmr":
        # `fetch_k` : taille du pool initial dans lequel MMR va piocher.
        # `lambda_mult` : poids de la pertinence vs diversité (cf. docstring config).
        search_kwargs["fetch_k"] = retriever_fetch_k_before_mmr
        search_kwargs["lambda_mult"] = retriever_mmr_lambda

    # `as_retriever` produit un Runnable autour du vectorstore. Le mode
    # `mmr` est implémenté nativement par Chroma (pas besoin de lib externe).
    return chroma_vector_store.as_retriever(
        search_type=retriever_search_strategy,
        search_kwargs=search_kwargs,
    )

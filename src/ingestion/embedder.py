"""
Étape 3 du pipeline d'ingestion : embedding + écriture dans Chroma.

Ce module fait deux choses :
    1. Instancie le modèle d'embedding HuggingFace (chargé localement,
       sans appel API).
    2. Indexe les chunks dans une base Chroma persistante sur disque,
       de sorte que la base survive entre deux exécutions du programme.

Le modèle d'embedding est chargé une seule fois (objet réutilisable) ;
sentence-transformers met le modèle dans le cache HuggingFace local au
premier run (~80 Mo pour all-MiniLM-L6-v2).
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


def build_local_huggingface_embedding_model(
    embedding_model_name: str,
) -> HuggingFaceEmbeddings:
    """
    Instancie le modèle d'embedding HuggingFace tournant en local.

    Le modèle est téléchargé au premier run (cache HuggingFace dans
    `~/.cache/huggingface/`) puis chargé en RAM. Le device est laissé
    en auto-détection par sentence-transformers (CPU si pas de GPU).

    Args:
        embedding_model_name: identifiant HuggingFace
            (ex: "sentence-transformers/all-MiniLM-L6-v2").

    Returns:
        HuggingFaceEmbeddings prêt à appeler `.embed_documents` /
        `.embed_query`.
    """
    # `HuggingFaceEmbeddings` enveloppe sentence-transformers. Le modèle
    # est chargé immédiatement (eager) à l'instanciation, donc l'appelant
    # voit le téléchargement du modèle au moment de cet appel.
    return HuggingFaceEmbeddings(model_name=embedding_model_name)


def index_chunks_into_persistent_chroma_collection(
    chunks_to_index: list[Document],
    embedding_model: HuggingFaceEmbeddings,
    chroma_persist_directory: Path,
    chroma_collection_name: str,
) -> Chroma:
    """
    Indexe une liste de chunks dans une base Chroma persistante.

    Crée (ou réouvre) une collection Chroma stockée sur disque, calcule
    les embeddings des chunks via `embedding_model`, et écrit le tout
    dans la collection. À la fin, la base est immédiatement requêtable.

    Note importante : si la collection existe déjà avec des données,
    `add_documents` AJOUTE les nouveaux chunks (il ne remplace pas).
    Pour repartir de zéro, supprimer le dossier `chroma_persist_directory`
    avant d'appeler cette fonction.

    Args:
        chunks_to_index: chunks à embedder + indexer (sortie de l'étape
            de chunking).
        embedding_model: modèle d'embedding à utiliser pour vectoriser
            les chunks.
        chroma_persist_directory: dossier où Chroma persiste l'index.
            Sera créé s'il n'existe pas.
        chroma_collection_name: nom de la collection Chroma cible.

    Returns:
        Chroma: l'instance du vectorstore, déjà peuplée et prête à être
        requêtée (typiquement par `.similarity_search` ou via un retriever).
    """
    # Crée le dossier de persistance s'il n'existe pas. Chroma le crée
    # automatiquement aussi, mais on est explicite pour la lisibilité.
    chroma_persist_directory.mkdir(parents=True, exist_ok=True)

    # Instancie le vectorstore Chroma "vide" (ou rouvre l'existant si le
    # dossier contient déjà une collection avec ce nom). Le paramètre
    # `embedding_function` est utilisé à la fois pour l'indexation et
    # pour les futures recherches similarity.
    chroma_vector_store = Chroma(
        collection_name=chroma_collection_name,
        embedding_function=embedding_model,
        persist_directory=str(chroma_persist_directory),
    )

    # Calcule les embeddings de tous les chunks et les écrit dans la
    # collection. Chroma persiste automatiquement sur disque depuis la
    # version 0.4+ (plus besoin d'appeler `.persist()` explicitement).
    chroma_vector_store.add_documents(documents=chunks_to_index)

    return chroma_vector_store

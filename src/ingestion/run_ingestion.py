"""
Orchestrateur du pipeline d'ingestion RAG (point d'entrée exécutable).

Enchaîne les 3 étapes :
    1. Chargement des PDF du dossier `data/` en `Document`s LangChain
       (un Document par page).
    2. Découpage des `Document`s en chunks bornés en tokens du modèle
       d'embedding (RecursiveCharacterTextSplitter token-aware).
    3. Calcul des embeddings + indexation dans une base Chroma
       persistante sur disque.

Lancement :
    python -m src.ingestion.run_ingestion

Toute la configuration (chemins, modèle, taille des chunks, persistance)
est lue depuis `src/config.py` (qui lit lui-même `.env` + variables
d'environnement). Aucune valeur n'est hardcodée ici.
"""

import logging
import sys
import time

from src.config import ApplicationSettings, load_application_settings
from src.ingestion.chunker import split_documents_into_token_sized_chunks
from src.ingestion.embedder import (
    build_local_huggingface_embedding_model,
    index_chunks_into_persistent_chroma_collection,
)
from src.ingestion.page_range_filter import (
    filter_documents_by_one_based_pages_to_keep,
    parse_one_based_page_ranges_specification,
)
from src.ingestion.pdf_loader import load_all_pdf_documents_from_directory


# Logger dédié au pipeline d'ingestion. Format simple, niveau INFO :
# en pédagogique on veut voir ce qui se passe à chaque étape.
ingestion_logger: logging.Logger = logging.getLogger("ingestion")


def configure_ingestion_logger(log_level: int = logging.INFO) -> None:
    """
    Configure le logger d'ingestion avec un format lisible.

    Évite de configurer le root logger (pollution des autres libs).
    Idempotent : ne ré-attache pas un handler s'il y en a déjà un.
    """
    if ingestion_logger.handlers:
        return
    log_handler = logging.StreamHandler(sys.stdout)
    log_handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(levelname)s | %(message)s", "%H:%M:%S")
    )
    ingestion_logger.addHandler(log_handler)
    ingestion_logger.setLevel(log_level)


def run_full_ingestion_pipeline(settings: ApplicationSettings) -> None:
    """
    Exécute le pipeline complet : load PDF → chunk → embed → index Chroma.

    Mesure le temps de chaque étape et logge les volumes (nb de pages,
    nb de chunks). Échoue tôt si le dossier source est vide.

    Args:
        settings: configuration validée du pipeline (cf. `ApplicationSettings`).
    """
    # ---- Étape 1 : chargement des PDF -------------------------------------
    ingestion_logger.info(
        "Étape 1/3 - Chargement des PDF depuis %s", settings.pdf_source_directory
    )
    step_start_timestamp = time.perf_counter()
    loaded_pdf_documents = load_all_pdf_documents_from_directory(
        pdf_source_directory=settings.pdf_source_directory,
    )
    step_elapsed_seconds = time.perf_counter() - step_start_timestamp
    ingestion_logger.info(
        "  -> %d page(s) chargée(s) en %.2fs",
        len(loaded_pdf_documents),
        step_elapsed_seconds,
    )

    # ---- Filtre optionnel de pages ----------------------------------------
    # Si un range est configuré, on élague AVANT le chunking : ça réduit le
    # bruit dans la base Chroma (formulaires vides, couvertures, etc.).
    one_based_pages_to_keep: set[int] = parse_one_based_page_ranges_specification(
        page_ranges_specification=settings.pdf_page_ranges_to_keep,
    )
    if one_based_pages_to_keep:
        page_count_before_filter: int = len(loaded_pdf_documents)
        loaded_pdf_documents = filter_documents_by_one_based_pages_to_keep(
            loaded_documents=loaded_pdf_documents,
            one_based_pages_to_keep=one_based_pages_to_keep,
        )
        ingestion_logger.info(
            "  -> filtrage par range '%s' : %d -> %d page(s) gardée(s)",
            settings.pdf_page_ranges_to_keep,
            page_count_before_filter,
            len(loaded_pdf_documents),
        )

    # ---- Étape 2 : chunking token-aware -----------------------------------
    ingestion_logger.info(
        "Étape 2/3 - Chunking (tokenizer=%s, size=%d tokens, overlap=%d tokens)",
        settings.embedding_model_name,
        settings.chunk_size_in_tokens,
        settings.chunk_overlap_in_tokens,
    )
    step_start_timestamp = time.perf_counter()
    chunked_documents = split_documents_into_token_sized_chunks(
        documents_to_split=loaded_pdf_documents,
        embedding_model_name=settings.embedding_model_name,
        chunk_size_in_tokens=settings.chunk_size_in_tokens,
        chunk_overlap_in_tokens=settings.chunk_overlap_in_tokens,
    )
    step_elapsed_seconds = time.perf_counter() - step_start_timestamp
    ingestion_logger.info(
        "  -> %d chunk(s) produit(s) en %.2fs",
        len(chunked_documents),
        step_elapsed_seconds,
    )

    # ---- Étape 3 : embedding + indexation Chroma --------------------------
    ingestion_logger.info(
        "Étape 3/3 - Embedding + indexation Chroma "
        "(collection=%s, persist=%s)",
        settings.chroma_collection_name,
        settings.chroma_persist_directory,
    )
    step_start_timestamp = time.perf_counter()
    # Charge le modèle d'embedding une seule fois pour toute la session
    embedding_model = build_local_huggingface_embedding_model(
        embedding_model_name=settings.embedding_model_name,
    )
    # Indexe tous les chunks dans Chroma (calcul des embeddings inclus)
    index_chunks_into_persistent_chroma_collection(
        chunks_to_index=chunked_documents,
        embedding_model=embedding_model,
        chroma_persist_directory=settings.chroma_persist_directory,
        chroma_collection_name=settings.chroma_collection_name,
    )
    step_elapsed_seconds = time.perf_counter() - step_start_timestamp
    ingestion_logger.info(
        "  -> indexation terminée en %.2fs", step_elapsed_seconds
    )

    ingestion_logger.info(
        "Ingestion terminée avec succès. Base Chroma disponible dans : %s",
        settings.chroma_persist_directory,
    )


def main() -> None:
    """
    Point d'entrée CLI : configure les logs, charge la config, lance le pipeline.
    """
    configure_ingestion_logger()
    application_settings = load_application_settings()
    run_full_ingestion_pipeline(settings=application_settings)


if __name__ == "__main__":
    main()

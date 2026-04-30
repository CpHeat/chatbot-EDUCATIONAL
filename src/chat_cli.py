"""
Interface CLI interactive pour le chatbot RAG.

Boucle REPL minimale :
    1. attend une question de l'utilisateur (`input()`),
    2. appelle `RagPipeline.stream_answer_tokens(...)`,
    3. affiche les sources retrouvées,
    4. stream la réponse du LLM token par token sur stdout.

Lancement :
    uv run python -m src.chat_cli

Cette CLI ne contient AUCUNE logique RAG : elle se contente de
consommer l'API publique de `RagPipeline`. Pour brancher Gradio ou
Chainlit plus tard, il suffira d'écrire un autre fichier qui consomme
la même classe.
"""

import sys
from pathlib import Path

from langchain_core.documents import Document

from src.config import load_application_settings
from src.rag.chain import RagPipeline


# Commandes spéciales reconnues dans la boucle CLI (en plus des questions).
# Liste ici plutôt qu'inline pour pouvoir l'étendre facilement.
EXIT_COMMAND_KEYWORDS: frozenset[str] = frozenset({"exit", "quit", "/q", ":q"})


def render_source_documents_summary(
    source_documents: list[Document],
) -> str:
    """
    Formate la liste des chunks sources en un bloc texte court pour la CLI.

    On affiche pour chaque chunk : le nom de fichier, la page, et un
    aperçu tronqué du contenu pour permettre à l'utilisateur de juger
    la pertinence des extraits remontés par le retriever.

    Args:
        source_documents: chunks remontés par le retriever.

    Returns:
        Bloc multiline prêt à être imprimé.
    """
    summary_lines: list[str] = ["Sources retrouvées :"]
    for chunk_index, chunk_document in enumerate(source_documents, start=1):
        # Nom de fichier (sans le chemin) + page humaine (1-indexée pour
        # l'utilisateur, alors que pypdf retourne 0-indexé)
        source_filename: str = Path(
            chunk_document.metadata.get("source", "?")
        ).name
        zero_indexed_page: int | str = chunk_document.metadata.get("page", "?")
        human_readable_page: int | str = (
            zero_indexed_page + 1
            if isinstance(zero_indexed_page, int)
            else zero_indexed_page
        )
        # Aperçu tronqué : 120 chars suffisent pour juger pertinence,
        # newlines remplacés par espaces pour rester sur une ligne.
        content_preview: str = (
            chunk_document.page_content[:120].replace("\n", " ").strip()
        )
        summary_lines.append(
            f"  [{chunk_index}] {source_filename} p.{human_readable_page} — "
            f"{content_preview}…"
        )
    return "\n".join(summary_lines)


def run_interactive_chat_loop(rag_pipeline: RagPipeline) -> None:
    """
    Boucle REPL principale : lit une question, affiche sources + réponse stream.

    Sortie propre via Ctrl-C, Ctrl-D, ou commandes `exit` / `quit`.
    Affiche les exceptions sans planter la boucle (le user peut continuer
    à poser des questions après une erreur LLM, par ex.).

    Args:
        rag_pipeline: instance prête à l'emploi.
    """
    print("=" * 70)
    print("Chatbot RAG — pose tes questions sur le PDF ingéré")
    print("Tape 'exit', 'quit' ou Ctrl-D pour sortir.")
    print("=" * 70)

    while True:
        # ---- Lecture de la question utilisateur ---------------------------
        # Try/except sur EOFError pour gérer Ctrl-D proprement, et
        # KeyboardInterrupt pour Ctrl-C.
        try:
            user_question: str = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAu revoir.")
            return

        # Lignes vides : on saute (le user a juste appuyé Entrée)
        if not user_question:
            continue
        # Commandes de sortie explicites
        if user_question.lower() in EXIT_COMMAND_KEYWORDS:
            print("Au revoir.")
            return

        # ---- Appel de la chaîne RAG en mode streaming --------------------
        # On capture toute exception ici pour ne pas tuer la boucle si Ollama
        # est down ou si le LLM lève une erreur ponctuelle.
        try:
            (
                retrieved_source_documents,
                streamed_tokens_iterator,
            ) = rag_pipeline.stream_answer_tokens(user_question=user_question)
        except Exception as rag_invocation_error:
            print(f"\n[Erreur lors de l'appel RAG] {rag_invocation_error}")
            continue

        # ---- Affichage des sources avant la génération -------------------
        # Permet à l'utilisateur de voir IMMÉDIATEMENT ce qui a été
        # remonté pendant qu'Ollama charge le modèle / commence à générer.
        print()
        print(render_source_documents_summary(retrieved_source_documents))
        print("\nRéponse :")

        # ---- Streaming de la réponse token par token ---------------------
        # `flush=True` est indispensable : sans ça stdout est line-buffered
        # et l'utilisateur ne verrait rien tant qu'un \n n'est pas émis.
        try:
            for token_string in streamed_tokens_iterator:
                print(token_string, end="", flush=True)
            # Newline final pour séparer proprement de la prochaine question
            print()
        except Exception as stream_error:
            print(f"\n[Erreur pendant le streaming] {stream_error}")
            continue


def main() -> None:
    """
    Point d'entrée CLI : charge la config, instancie le pipeline, lance la REPL.
    """
    application_settings = load_application_settings()
    print("Chargement du pipeline RAG (modèle d'embedding + Chroma + Ollama)...")
    try:
        rag_pipeline = RagPipeline(application_settings=application_settings)
    except FileNotFoundError as missing_index_error:
        # Cas le plus fréquent : l'utilisateur a lancé le chat avant
        # d'avoir lancé l'ingestion. Message actionnable.
        print(f"Erreur : {missing_index_error}", file=sys.stderr)
        sys.exit(1)
    print("Pipeline prêt.\n")
    run_interactive_chat_loop(rag_pipeline=rag_pipeline)


if __name__ == "__main__":
    main()

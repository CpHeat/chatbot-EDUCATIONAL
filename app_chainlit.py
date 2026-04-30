"""
Interface web Chainlit pour le chatbot RAG (2 modes via ChatProfile).

Lancement :
    uv run chainlit run app_chainlit.py

Le serveur écoute par défaut sur http://localhost:8000.

L'utilisateur choisit son mode au démarrage de la session via
`cl.ChatProfile` :

    1. **Q&R sur le référentiel** : pose une question sur le RNCP, le bot
       répond avec sources cliquables. Mémoire conversationnelle activée
       (multi-tours avec reformulation history-aware).

    2. **Analyse de projet RNCP** : décris un projet en langage naturel,
       le bot produit un rapport markdown structuré : compétences
       couvertes (avec C-code + justification + extrait référentiel),
       compétences manquantes, recommandations. Mode one-shot (pas
       d'historique multi-tours pour ce cas d'usage).

Architecture : ce module est une couche UI MINCE au-dessus de
`RagPipeline`. Toute la logique RAG vit dans `src/rag/chain.py`.
"""

from pathlib import Path

import chainlit as cl
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from src.config import load_application_settings
from src.rag.chain import RagPipeline


# ---- Identifiants des modes / clés de session ---------------------------
# Centralisés ici pour ne pas avoir de strings magiques disséminées.

CHAT_PROFILE_NAME_QA: str = "Q&R Référentiel"
CHAT_PROFILE_NAME_ANALYSIS: str = "Analyse de projet RNCP"

SESSION_KEY_RAG_PIPELINE: str = "rag_pipeline"
SESSION_KEY_CHAT_HISTORY: str = "chat_history"
SESSION_KEY_MAX_HISTORY_TURNS: str = "max_history_turns"
SESSION_KEY_ACTIVE_MODE: str = "active_mode"


def truncate_chat_history_to_max_turns(
    full_chat_history: list[BaseMessage],
    max_history_turns: int,
) -> list[BaseMessage]:
    """
    Tronque l'historique pour ne garder que les `max_history_turns` derniers tours.

    Un "tour" = 1 `HumanMessage` + 1 `AIMessage`. On garde donc au
    maximum `2 * max_history_turns` messages, en privilégiant les plus récents.

    Args:
        full_chat_history: historique complet depuis le début de la session.
        max_history_turns: nombre max de tours à garder. 0 = mémoire désactivée.

    Returns:
        Historique tronqué (les N*2 derniers messages).
    """
    if max_history_turns <= 0:
        return []
    max_messages_to_keep: int = max_history_turns * 2
    return full_chat_history[-max_messages_to_keep:]


def build_chainlit_pdf_elements_from_source_documents(
    source_documents: list[Document],
) -> tuple[list[cl.Pdf], list[str]]:
    """
    Convertit les chunks sources en éléments `cl.Pdf` cliquables.

    Déduplication par couple (chemin PDF, page) pour ne pas générer
    plusieurs entrées identiques quand deux chunks proviennent de la
    même page.

    Args:
        source_documents: chunks remontés par le retriever.

    Returns:
        tuple :
            - `pdf_elements` : éléments à attacher au message Chainlit.
            - `pdf_element_names` : noms à inclure dans le content du
              message pour rendre les liens cliquables.
    """
    deduplicated_source_keys: dict[tuple[str, int], None] = {}
    for chunk_document in source_documents:
        source_pdf_path: str = chunk_document.metadata.get("source", "")
        zero_indexed_page: int = chunk_document.metadata.get("page", 0)
        if source_pdf_path:
            deduplicated_source_keys[(source_pdf_path, zero_indexed_page)] = None

    pdf_elements: list[cl.Pdf] = []
    pdf_element_names: list[str] = []
    for source_index, (source_pdf_path, zero_indexed_page) in enumerate(
        deduplicated_source_keys, start=1
    ):
        # Chainlit numérote les pages en 1-indexé (UX humaine), alors que
        # les métadonnées LangChain sont 0-indexées.
        human_readable_page: int = zero_indexed_page + 1
        pdf_filename: str = Path(source_pdf_path).name
        element_name: str = (
            f"source_{source_index}_{pdf_filename}_p{human_readable_page}"
        )
        pdf_elements.append(
            cl.Pdf(
                name=element_name,
                path=source_pdf_path,
                page=human_readable_page,
                display="side",
            )
        )
        pdf_element_names.append(element_name)

    return pdf_elements, pdf_element_names


def render_qa_message_footer_markdown(
    pdf_element_names: list[str],
    standalone_question: str,
    original_question: str,
) -> str:
    """
    Footer markdown pour le mode Q&R : sources + question reformulée si différente.
    """
    footer_sections: list[str] = []
    if standalone_question.strip() != original_question.strip():
        footer_sections.append(
            f"**Question reformulée pour le retrieve :** _{standalone_question}_"
        )
    if pdf_element_names:
        formatted_links: str = " · ".join(f"[{name}]" for name in pdf_element_names)
        footer_sections.append(f"**Sources :** {formatted_links}")
    if not footer_sections:
        return ""
    return "\n\n---\n" + "\n\n".join(footer_sections)


def render_analysis_message_footer_markdown(pdf_element_names: list[str]) -> str:
    """
    Footer markdown pour le mode analyse : juste la liste des extraits référentiel.
    """
    if not pdf_element_names:
        return ""
    formatted_links: str = " · ".join(f"[{name}]" for name in pdf_element_names)
    return f"\n\n---\n**Extraits du référentiel utilisés :** {formatted_links}"


# ============================================================================
# Hooks Chainlit
# ============================================================================


@cl.set_chat_profiles
async def configure_chat_profiles(
    current_user: cl.User | None = None,
    chat_profile_id: str | None = None,
) -> list[cl.ChatProfile]:
    """
    Déclare les 2 modes sélectionnables au démarrage de la session.

    Chainlit affiche un sélecteur en haut de la page d'accueil ; le
    profil choisi est ensuite accessible dans `on_chat_start` via
    `cl.user_session.get("chat_profile")`.

    Args:
        current_user: utilisateur authentifié (None si pas d'auth — c'est
            notre cas ici). Permettrait de filtrer les profils par rôle.
        chat_profile_id: id du profil sélectionné — non utilisé ici, mais
            requis par la signature du décorateur Chainlit.

    Returns:
        list[cl.ChatProfile]: les 2 modes disponibles, dans l'ordre
        d'affichage.
    """
    return [
        cl.ChatProfile(
            name=CHAT_PROFILE_NAME_QA,
            markdown_description=(
                "**Mode Q&R** — Pose des questions sur le référentiel "
                "RNCP « Développeur en Intelligence Artificielle ». "
                "Mémoire multi-tours activée : tu peux faire des suivis "
                "avec des pronoms (« et le bloc 3 ? »)."
            ),
            icon="https://api.iconify.design/lucide/messages-square.svg",
        ),
        cl.ChatProfile(
            name=CHAT_PROFILE_NAME_ANALYSIS,
            markdown_description=(
                "**Mode Analyse de projet** — Décris un projet en "
                "langage naturel (technos, fonctionnalités, livrables) "
                "et reçois un rapport structuré : compétences RNCP "
                "couvertes, compétences manquantes, recommandations."
            ),
            icon="https://api.iconify.design/lucide/clipboard-check.svg",
        ),
    ]


@cl.on_chat_start
async def on_chat_start_initialize_rag_pipeline() -> None:
    """
    Hook Chainlit appelé à l'ouverture d'une nouvelle session.

    Lit le profile choisi par l'utilisateur, init le pipeline (lourd,
    fait une seule fois par session), et adapte le message de bienvenue
    selon le mode.
    """
    loading_message = cl.Message(
        content="Initialisation du pipeline RAG (modèle d'embedding + Chroma + Ollama)…"
    )
    await loading_message.send()

    application_settings = load_application_settings()
    rag_pipeline = RagPipeline(application_settings=application_settings)

    # Lecture du profile sélectionné par l'utilisateur dans le sélecteur
    # Chainlit. Fallback sur Q&R si rien (cas où un seul profil dispo).
    selected_chat_profile: str = (
        cl.user_session.get("chat_profile") or CHAT_PROFILE_NAME_QA
    )

    cl.user_session.set(SESSION_KEY_RAG_PIPELINE, rag_pipeline)
    cl.user_session.set(SESSION_KEY_CHAT_HISTORY, [])
    cl.user_session.set(
        SESSION_KEY_MAX_HISTORY_TURNS, application_settings.max_history_turns
    )
    cl.user_session.set(SESSION_KEY_ACTIVE_MODE, selected_chat_profile)

    # Message de bienvenue adapté au mode
    if selected_chat_profile == CHAT_PROFILE_NAME_ANALYSIS:
        welcome_text: str = (
            "**Mode Analyse de projet RNCP activé.**\n\n"
            "Décris ton projet en langage naturel — technos, "
            "fonctionnalités, livrables, méthodologie.\n\n"
            "Exemple : « API FastAPI servant un modèle de "
            "classification d'images, conteneurisée avec Docker, CI/CD "
            "via GitHub Actions, monitoring avec Prometheus, "
            "déploiement sur AWS EKS. »\n\n"
            "Tu recevras un rapport structuré avec les compétences "
            "couvertes, les manques, et des recommandations."
        )
    else:
        history_status: str = (
            f"Mémoire activée : je garde les "
            f"{application_settings.max_history_turns} derniers tours."
            if application_settings.max_history_turns > 0
            else "Mémoire désactivée (Q&A pur)."
        )
        welcome_text = (
            "**Mode Q&R sur le référentiel RNCP activé.**\n\n"
            f"{history_status}\n\n"
            "Pose ta question sur le référentiel. Les pages PDF "
            "utilisées comme sources s'afficheront en panneau latéral."
        )

    loading_message.content = welcome_text
    await loading_message.update()


@cl.on_message
async def on_message_dispatch_to_active_mode(user_message: cl.Message) -> None:
    """
    Hook Chainlit appelé à chaque message — dispatch selon le mode actif.

    Args:
        user_message: message brut de l'utilisateur.
    """
    rag_pipeline: RagPipeline | None = cl.user_session.get(SESSION_KEY_RAG_PIPELINE)
    if rag_pipeline is None:
        await cl.Message(
            content="Pipeline RAG non initialisé — recharge la page."
        ).send()
        return

    active_mode: str = (
        cl.user_session.get(SESSION_KEY_ACTIVE_MODE) or CHAT_PROFILE_NAME_QA
    )

    # Dispatcher : selon le mode actif, on appelle la bonne méthode du
    # pipeline. Les deux modes ont une UX très différente (Q&A multi-tours
    # vs analyse one-shot) donc on garde les handlers séparés.
    if active_mode == CHAT_PROFILE_NAME_ANALYSIS:
        await handle_project_coverage_analysis_message(
            user_message=user_message, rag_pipeline=rag_pipeline
        )
    else:
        await handle_qa_message_with_history(
            user_message=user_message, rag_pipeline=rag_pipeline
        )


async def handle_qa_message_with_history(
    user_message: cl.Message,
    rag_pipeline: RagPipeline,
) -> None:
    """
    Handler pour le mode Q&R (history-aware, multi-tours).

    1. Récupère l'historique depuis la session.
    2. Appelle `astream_answer_with_history` (reformule + retrieve + stream).
    3. Stream la réponse + affiche sources.
    4. Append `HumanMessage` + `AIMessage` à l'historique (tronqué).
    """
    # Fallbacks explicites : `cl.user_session.get` retourne Optional[Any],
    # donc on coerce vers les types attendus pour le reste du handler.
    chat_history: list[BaseMessage] = (
        cl.user_session.get(SESSION_KEY_CHAT_HISTORY) or []
    )
    max_history_turns: int = (
        cl.user_session.get(SESSION_KEY_MAX_HISTORY_TURNS) or 0
    )
    user_question_content: str = user_message.content

    try:
        (
            retrieved_source_documents,
            standalone_question,
            async_token_iterator,
        ) = await rag_pipeline.astream_answer_with_history(
            user_question=user_question_content,
            chat_history=chat_history,
        )
    except Exception as rag_error:
        await cl.Message(content=f"Erreur RAG : `{rag_error}`").send()
        return

    pdf_elements, pdf_element_names = build_chainlit_pdf_elements_from_source_documents(
        source_documents=retrieved_source_documents,
    )
    answer_message = cl.Message(content="", elements=pdf_elements)

    accumulated_answer_text_parts: list[str] = []
    try:
        async for token_string in async_token_iterator:
            await answer_message.stream_token(token_string)
            accumulated_answer_text_parts.append(token_string)
    except Exception as stream_error:
        error_marker: str = f"\n\n[Erreur pendant le streaming : {stream_error}]"
        await answer_message.stream_token(error_marker)
        accumulated_answer_text_parts.append(error_marker)

    answer_message.content += render_qa_message_footer_markdown(
        pdf_element_names=pdf_element_names,
        standalone_question=standalone_question,
        original_question=user_question_content,
    )
    await answer_message.update()

    # Mise à jour de l'historique (sans le footer markdown qui est UI-only)
    final_answer_text: str = "".join(accumulated_answer_text_parts)
    updated_chat_history: list[BaseMessage] = [
        *chat_history,
        HumanMessage(content=user_question_content),
        AIMessage(content=final_answer_text),
    ]
    cl.user_session.set(
        SESSION_KEY_CHAT_HISTORY,
        truncate_chat_history_to_max_turns(
            full_chat_history=updated_chat_history,
            max_history_turns=max_history_turns,
        ),
    )


async def handle_project_coverage_analysis_message(
    user_message: cl.Message,
    rag_pipeline: RagPipeline,
) -> None:
    """
    Handler pour le mode "analyse de projet RNCP" (one-shot, pas de mémoire).

    1. Prend la description complète du projet (le message utilisateur).
    2. Appelle `astream_project_coverage_analysis` (retrieve large + LLM
       avec prompt structuré).
    3. Stream le rapport markdown + affiche les extraits référentiel
       utilisés en sources cliquables.
    """
    project_description_content: str = user_message.content

    try:
        (
            retrieved_source_documents,
            async_token_iterator,
        ) = await rag_pipeline.astream_project_coverage_analysis(
            project_description=project_description_content,
        )
    except Exception as analysis_error:
        await cl.Message(
            content=f"Erreur lors de l'analyse : `{analysis_error}`"
        ).send()
        return

    pdf_elements, pdf_element_names = build_chainlit_pdf_elements_from_source_documents(
        source_documents=retrieved_source_documents,
    )
    analysis_message = cl.Message(content="", elements=pdf_elements)

    try:
        async for token_string in async_token_iterator:
            await analysis_message.stream_token(token_string)
    except Exception as stream_error:
        await analysis_message.stream_token(
            f"\n\n[Erreur pendant le streaming : {stream_error}]"
        )

    analysis_message.content += render_analysis_message_footer_markdown(
        pdf_element_names=pdf_element_names,
    )
    await analysis_message.update()

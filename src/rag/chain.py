"""
Composant 4 (orchestrateur) de la chaîne RAG : la CHAÎNE LCEL elle-même.

Ce module assemble les briques retriever + prompt + LLM en une chaîne
LCEL (LangChain Expression Language) :

    {context (retriever -> format), question, chat_history}
        -> prompt -> llm -> parser

Trois APIs publiques sont exposées sur `RagPipeline` :
    - `answer_question` : sync, bloquant, retourne réponse + sources.
    - `astream_answer_tokens` : async, streaming, mode Q&A SANS mémoire.
    - `astream_answer_with_history` : async, streaming, mode multi-tours
      avec reformulation préalable de la question (history-aware RAG).

Le mode history-aware suit le pattern standard :
    1. Si l'historique n'est pas vide, on REFORMULE la question en
       standalone via un mini-LLM call (« et ses prérequis ? » devient
       « Quels sont les prérequis du Bloc 2 du titre RNCP 37827 ? »).
    2. Le retrieve se fait sur la question reformulée → meilleur recall.
    3. La génération utilise le prompt principal augmenté de l'historique
       complet pour pouvoir produire des réponses contextuelles fluides.

`RagPipeline` est volontairement pensée pour être réutilisée depuis
n'importe quelle UI (CLI, Gradio, Chainlit, FastAPI...) : c'est le seul
point d'entrée à connaître côté frontend.
"""

from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_ollama import ChatOllama

from src.config import ApplicationSettings
from src.rag.llm import build_chat_ollama_client
from src.rag.prompt import (
    build_project_coverage_analysis_prompt_template,
    build_question_reformulation_prompt_template,
    build_rag_chat_prompt_template,
)
from src.rag.retriever import (
    build_configurable_chroma_retriever,
    load_persistent_chroma_vector_store,
)


def format_retrieved_documents_as_context_string(
    retrieved_documents: list[Document],
) -> str:
    """
    Concatène une liste de chunks en un seul bloc de texte pour le prompt.

    Préfixe chaque chunk par sa source (nom de fichier + page) afin que
    le LLM puisse théoriquement citer la source dans sa réponse, et
    sépare les chunks par une ligne blanche pour la lisibilité.

    Args:
        retrieved_documents: chunks renvoyés par le retriever.

    Returns:
        Une chaîne unique formatée, prête à être injectée dans le prompt.
    """
    formatted_chunk_blocks: list[str] = []
    for chunk_index, chunk_document in enumerate(retrieved_documents, start=1):
        # Métadonnées attendues : `source` (chemin du PDF) et `page` (0-indexée)
        # — produites par PyMuPDFLoader puis propagées par le splitter.
        source_path: str = chunk_document.metadata.get("source", "inconnu")
        # On ne garde que le nom de fichier pour ne pas polluer le prompt
        # avec des chemins absolus longs.
        source_filename: str = source_path.rsplit("/", 1)[-1]
        page_number: int | str = chunk_document.metadata.get("page", "?")
        formatted_chunk_blocks.append(
            f"[Extrait {chunk_index} | source: {source_filename}, page {page_number}]\n"
            f"{chunk_document.page_content}"
        )
    return "\n\n".join(formatted_chunk_blocks)


def build_rag_lcel_chain(
    similarity_retriever: VectorStoreRetriever,
    rag_prompt_template: ChatPromptTemplate,
    chat_ollama_client: ChatOllama,
) -> Runnable:
    """
    Construit la chaîne LCEL canonique pour le RAG question -> réponse.

    Topologie (mode Q&A sans historique) :

        question (str)
            |
            +--> retriever -> format_docs ----+
            |                                 |
            +--> RunnablePassthrough ---------+
                                              |
                                              v
                                          prompt
                                              |
                                              v
                                            llm
                                              |
                                              v
                                       StrOutputParser
                                              |
                                              v
                                        answer (str)

    Le prompt template inclut un `MessagesPlaceholder("chat_history",
    optional=True)` : si on n'injecte pas la variable, le placeholder
    est silencieusement ignoré. Cette chaîne fonctionne donc en
    Q&A pur (pas d'historique).

    Args:
        similarity_retriever: retriever construit sur la base Chroma.
        rag_prompt_template: prompt à variables `{context}`, `{question}`,
            et placeholder optionnel `chat_history`.
        chat_ollama_client: client ChatOllama (LLM local).

    Returns:
        Runnable LCEL invocable via `.invoke(question_str)` ou `.stream(...)`.
    """
    retrieve_then_format_runnable: Runnable = (
        similarity_retriever | format_retrieved_documents_as_context_string
    )
    parallel_context_and_question: Runnable = RunnableParallel(
        context=retrieve_then_format_runnable,
        question=RunnablePassthrough(),
    )
    return (
        parallel_context_and_question
        | rag_prompt_template
        | chat_ollama_client
        | StrOutputParser()
    )


def build_question_reformulation_lcel_chain(
    reformulation_prompt_template: ChatPromptTemplate,
    chat_ollama_client: ChatOllama,
) -> Runnable:
    """
    Construit la mini-chaîne LCEL qui reformule une question follow-up.

    Topologie :

        {question, chat_history}  -> prompt -> llm -> StrOutputParser
                                                        |
                                                        v
                                              standalone_question (str)

    Cette chaîne est appelée AVANT le retrieve quand l'historique n'est
    pas vide. Le coût est un appel LLM supplémentaire (~30-60s sur CPU
    avec qwen2.5:3b), mais c'est ce qui rend le retrieve utile sur les
    follow-ups.

    Args:
        reformulation_prompt_template: prompt qui demande au LLM de
            reformuler la question en standalone.
        chat_ollama_client: même client LLM que la chaîne principale
            (pas besoin d'instancier deux fois le modèle).

    Returns:
        Runnable invocable via `.invoke({"question": ..., "chat_history": [...]})`.
    """
    # Pas de retrieve ici : la chaîne de reformulation n'a besoin que
    # de la question + l'historique. Le contexte du PDF n'est pas
    # pertinent pour reformuler (on ne sait pas encore quoi retrieve).
    return reformulation_prompt_template | chat_ollama_client | StrOutputParser()


@dataclass(frozen=True, slots=True)
class RagAnswerWithSources:
    """
    Résultat d'une question RAG : la réponse + les chunks sources utilisés.

    Attributes:
        answer_text: réponse générée par le LLM.
        source_documents: chunks (avec métadonnées `source`/`page`) qui
            ont été passés au LLM dans le contexte. Utile pour permettre
            à l'utilisateur de vérifier la provenance de la réponse.
    """

    answer_text: str
    source_documents: list[Document]


class RagPipeline:
    """
    Pipeline RAG haut-niveau, prêt à être réutilisé par n'importe quelle UI.

    Encapsule le chargement (vectorstore, retriever, prompt, LLM) et la
    construction des chaînes LCEL. Expose une API à 4 niveaux :

        - `answer_question` : sync, Q&A sans mémoire (debug/scripting).
        - `astream_answer_tokens` : async streaming, Q&A sans mémoire (CLI).
        - `astream_answer_with_history` : async streaming, multi-tours
          avec reformulation (Chainlit / UI conversationnelle).
        - `astream_project_coverage_analysis` : async streaming, mode
          "analyse de projet RNCP" (rapport structuré couverture/manques).

    L'instanciation est coûteuse (chargement du modèle d'embedding,
    ouverture de Chroma, init du client Ollama) : crée UNE instance et
    réutilise-la sur la durée de vie de l'application.
    """

    def __init__(self, application_settings: ApplicationSettings) -> None:
        """
        Construit toutes les briques de la chaîne et les chaînes LCEL.

        Args:
            application_settings: configuration validée (cf. `config.py`).
        """
        # Chargement du vectorstore Chroma persistant (créé par l'ingestion)
        chroma_vector_store = load_persistent_chroma_vector_store(
            chroma_persist_directory=application_settings.chroma_persist_directory,
            chroma_collection_name=application_settings.chroma_collection_name,
            embedding_model_name=application_settings.embedding_model_name,
        )
        # Retriever Q&R (top_k modéré pour des questions ciblées)
        self._similarity_retriever: VectorStoreRetriever = (
            build_configurable_chroma_retriever(
                chroma_vector_store=chroma_vector_store,
                retriever_search_strategy=application_settings.retriever_search_strategy,
                retriever_top_k=application_settings.retriever_top_k,
                retriever_fetch_k_before_mmr=application_settings.retriever_fetch_k_before_mmr,
                retriever_mmr_lambda=application_settings.retriever_mmr_lambda,
            )
        )
        # Retriever analyse projet (top_k plus large : une description de
        # projet couvre plusieurs compétences à la fois, on a besoin de
        # plus de matière pour cartographier la couverture).
        self._project_analysis_retriever: VectorStoreRetriever = (
            build_configurable_chroma_retriever(
                chroma_vector_store=chroma_vector_store,
                retriever_search_strategy=application_settings.retriever_search_strategy,
                retriever_top_k=application_settings.analysis_retriever_top_k,
                retriever_fetch_k_before_mmr=max(
                    application_settings.retriever_fetch_k_before_mmr,
                    application_settings.analysis_retriever_top_k * 2,
                ),
                retriever_mmr_lambda=application_settings.retriever_mmr_lambda,
            )
        )
        # Prompts (Q&R, reformulation, analyse projet)
        self._rag_prompt_template: ChatPromptTemplate = build_rag_chat_prompt_template()
        self._reformulation_prompt_template: ChatPromptTemplate = (
            build_question_reformulation_prompt_template()
        )
        self._project_analysis_prompt_template: ChatPromptTemplate = (
            build_project_coverage_analysis_prompt_template()
        )
        # LLM partagé : un seul client Ollama réutilisé par les deux chaînes,
        # pas besoin de charger le modèle deux fois en RAM.
        self._chat_ollama_client: ChatOllama = build_chat_ollama_client(
            ollama_model_name=application_settings.ollama_model_name,
            ollama_base_url=application_settings.ollama_base_url,
            ollama_temperature=application_settings.ollama_temperature,
            ollama_max_output_tokens=application_settings.ollama_max_output_tokens,
            ollama_repeat_penalty=application_settings.ollama_repeat_penalty,
        )
        # Chaîne LCEL de reformulation (pré-construite, réutilisable)
        self._question_reformulation_chain: Runnable = (
            build_question_reformulation_lcel_chain(
                reformulation_prompt_template=self._reformulation_prompt_template,
                chat_ollama_client=self._chat_ollama_client,
            )
        )
        # Chaîne LCEL principale (Q&A sans mémoire) — toujours utile
        # pour `answer_question` et `astream_answer_tokens`.
        self._rag_lcel_chain: Runnable = build_rag_lcel_chain(
            similarity_retriever=self._similarity_retriever,
            rag_prompt_template=self._rag_prompt_template,
            chat_ollama_client=self._chat_ollama_client,
        )

    def answer_question(self, user_question: str) -> RagAnswerWithSources:
        """
        Répond à une question en mode bloquant (synchrone), SANS mémoire.

        Effectue le retrieve EXPLICITEMENT en amont pour récupérer les
        sources et les retourner en plus de la réponse.

        Args:
            user_question: question en langage naturel.

        Returns:
            RagAnswerWithSources: réponse générée + chunks sources utilisés.
        """
        retrieved_documents: list[Document] = self._similarity_retriever.invoke(
            user_question
        )
        context_string: str = format_retrieved_documents_as_context_string(
            retrieved_documents
        )
        formatted_prompt_messages = self._rag_prompt_template.format_messages(
            context=context_string, question=user_question
        )
        llm_response = self._chat_ollama_client.invoke(formatted_prompt_messages)
        return RagAnswerWithSources(
            answer_text=str(llm_response.content),
            source_documents=retrieved_documents,
        )

    def stream_answer_tokens(
        self, user_question: str
    ) -> tuple[list[Document], Iterator[str]]:
        """
        Répond à une question en mode streaming (token par token), SANS mémoire.

        Renvoie d'abord les sources (déjà calculées) pour que l'UI puisse
        les afficher avant le début de la génération, puis un itérateur
        de tokens à consommer au fur et à mesure.

        Args:
            user_question: question en langage naturel.

        Returns:
            tuple `(source_documents, token_iterator)`.
        """
        retrieved_documents: list[Document] = self._similarity_retriever.invoke(
            user_question
        )
        context_string: str = format_retrieved_documents_as_context_string(
            retrieved_documents
        )
        formatted_prompt_messages = self._rag_prompt_template.format_messages(
            context=context_string, question=user_question
        )

        def lazy_token_string_iterator() -> Iterator[str]:
            for ai_message_chunk in self._chat_ollama_client.stream(
                formatted_prompt_messages
            ):
                yield str(ai_message_chunk.content)

        return retrieved_documents, lazy_token_string_iterator()

    async def astream_answer_tokens(
        self, user_question: str
    ) -> tuple[list[Document], AsyncIterator[str]]:
        """
        Variante ASYNC de `stream_answer_tokens` (pour Chainlit/FastAPI/etc.).

        Comportement identique à la version sync, mais via `ainvoke` /
        `astream` natifs LangChain pour ne pas bloquer la boucle asyncio.
        Pas de mémoire conversationnelle (utiliser
        `astream_answer_with_history` pour le multi-tours).

        Args:
            user_question: question en langage naturel.

        Returns:
            tuple `(source_documents, token_async_iterator)`.
        """
        retrieved_documents: list[Document] = await self._similarity_retriever.ainvoke(
            user_question
        )
        context_string: str = format_retrieved_documents_as_context_string(
            retrieved_documents
        )
        formatted_prompt_messages = self._rag_prompt_template.format_messages(
            context=context_string, question=user_question
        )

        async def lazy_async_token_iterator() -> AsyncIterator[str]:
            async for ai_message_chunk in self._chat_ollama_client.astream(
                formatted_prompt_messages
            ):
                yield str(ai_message_chunk.content)

        return retrieved_documents, lazy_async_token_iterator()

    async def _areformulate_question_to_standalone(
        self,
        user_question: str,
        chat_history: list[BaseMessage],
    ) -> str:
        """
        Reformule une question follow-up en question auto-suffisante (async).

        Si l'historique est vide, retourne la question telle quelle (la
        reformulation serait inutile et coûteuse).
        Sinon, appelle le LLM via `_question_reformulation_chain` pour
        produire une question résolvant les pronoms/références implicites
        à partir de l'historique.

        Args:
            user_question: question brute de l'utilisateur.
            chat_history: liste alternée de `HumanMessage`/`AIMessage`
                représentant les tours précédents de la conversation.

        Returns:
            str : question reformulée (auto-suffisante), ou la question
            d'origine si l'historique est vide.
        """
        # Optimisation : pas d'historique => pas besoin de reformuler.
        # Économise un appel LLM coûteux (60-150s sur CPU).
        if not chat_history:
            return user_question

        # Le LLM reçoit l'historique entier + la question, et doit cracher
        # une question reformulée. La sortie passe par StrOutputParser
        # donc on récupère directement une string.
        reformulated_question: str = await self._question_reformulation_chain.ainvoke(
            {
                "question": user_question,
                "chat_history": chat_history,
            }
        )
        # On strip pour enlever d'éventuels retours à la ligne ou guillemets
        # parasites que le LLM aurait ajoutés malgré le prompt strict.
        return reformulated_question.strip().strip('"').strip("'")

    async def astream_answer_with_history(
        self,
        user_question: str,
        chat_history: list[BaseMessage],
    ) -> tuple[list[Document], str, AsyncIterator[str]]:
        """
        Répond à une question en streaming, AVEC mémoire conversationnelle.

        Pipeline :
            1. Reformule la question en standalone si l'historique n'est
               pas vide (un appel LLM, ~60s sur CPU).
            2. Retrieve sur la question reformulée → chunks pertinents.
            3. Génère la réponse en streaming, en injectant l'historique
               complet dans le prompt principal (le LLM peut faire
               référence aux échanges précédents pour produire une
               réponse contextuelle fluide).

        Args:
            user_question: question brute (peut contenir des pronoms,
                références implicites au contexte conversationnel).
            chat_history: list[BaseMessage] des tours précédents (alternance
                HumanMessage / AIMessage). Vide pour le premier tour.

        Returns:
            tuple `(source_documents, standalone_question, token_async_iterator)` :
                - `source_documents` : chunks remontés (déjà calculés,
                  affichables tout de suite par l'UI).
                - `standalone_question` : question telle qu'elle a été
                  envoyée au retriever (utile pour debug/affichage).
                - `token_async_iterator` : générateur async des tokens
                  de la réponse.
        """
        # Étape 1 : reformulation (no-op si pas d'historique)
        standalone_question: str = await self._areformulate_question_to_standalone(
            user_question=user_question,
            chat_history=chat_history,
        )

        # Étape 2 : retrieve sur la version reformulée
        retrieved_documents: list[Document] = await self._similarity_retriever.ainvoke(
            standalone_question
        )
        context_string: str = format_retrieved_documents_as_context_string(
            retrieved_documents
        )

        # Étape 3 : génération avec historique injecté
        # On passe la question ORIGINALE (pas la reformulée) en `human`
        # pour que l'historique reste cohérent du point de vue du LLM
        # (l'utilisateur a posé la question telle qu'elle, pas la version reformulée).
        formatted_prompt_messages = self._rag_prompt_template.format_messages(
            context=context_string,
            chat_history=chat_history,
            question=user_question,
        )

        async def lazy_async_token_iterator() -> AsyncIterator[str]:
            async for ai_message_chunk in self._chat_ollama_client.astream(
                formatted_prompt_messages
            ):
                yield str(ai_message_chunk.content)

        return retrieved_documents, standalone_question, lazy_async_token_iterator()

    async def astream_project_coverage_analysis(
        self,
        project_description: str,
    ) -> tuple[list[Document], AsyncIterator[str]]:
        """
        Analyse la couverture RNCP d'un projet décrit en langage naturel (async stream).

        Mode one-shot (pas d'historique) : l'utilisateur soumet une
        description complète de projet, le système retourne un rapport
        markdown structuré avec :
            - les compétences RNCP couvertes (avec extrait + justification)
            - les compétences non couvertes ou à approfondir
            - 2-3 recommandations pour améliorer la couverture

        Pipeline :
            1. Retrieve sur la description complète du projet (top_k
               élevé pour cartographier plusieurs compétences à la fois).
            2. Format des chunks en contexte du prompt d'analyse.
            3. Stream la réponse du LLM (rapport markdown).

        Args:
            project_description: description en langage naturel du projet
                à analyser (ex: « API FastAPI + Docker + GitHub Actions
                pour servir un modèle de classification d'images »).

        Returns:
            tuple `(source_documents, token_async_iterator)` :
                - `source_documents` : extraits du référentiel utilisés
                  comme contexte (UI peut les afficher en sources).
                - `token_async_iterator` : générateur async des tokens
                  du rapport.
        """
        # Retrieve élargi : la description du projet sert de "question"
        # globale pour récupérer tous les passages du référentiel
        # potentiellement pertinents (compétences, critères d'évaluation,
        # blocs de compétences, etc.).
        retrieved_documents: list[Document] = (
            await self._project_analysis_retriever.ainvoke(project_description)
        )
        context_string: str = format_retrieved_documents_as_context_string(
            retrieved_documents
        )

        # Le prompt d'analyse a 2 variables : context (extraits référentiel)
        # et project_description (input utilisateur côté human).
        formatted_prompt_messages = (
            self._project_analysis_prompt_template.format_messages(
                context=context_string,
                project_description=project_description,
            )
        )

        async def lazy_async_token_iterator() -> AsyncIterator[str]:
            async for ai_message_chunk in self._chat_ollama_client.astream(
                formatted_prompt_messages
            ):
                yield str(ai_message_chunk.content)

        return retrieved_documents, lazy_async_token_iterator()

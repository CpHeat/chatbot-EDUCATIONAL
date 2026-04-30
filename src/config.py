"""
Configuration centralisée du projet.

Toutes les valeurs paramétrables (chemins, nom du modèle d'embedding, taille
des chunks, paramètres de persistance Chroma, modèle LLM Ollama, top-k du
retriever, température du LLM) sont déclarées ici via Pydantic Settings.
Aucune valeur métier n'est hardcodée dans le reste du code : tout passe par
cet objet `ApplicationSettings`.

Les valeurs peuvent être surchargées :
    - via un fichier `.env` à la racine du projet (cf. `.env.example`)
    - via des variables d'environnement classiques

Convention : tous les chemins de fichiers/dossiers sont résolus en chemins
absolus à partir de la racine du projet (le dossier qui contient ce module).
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Racine du projet : remonte de deux niveaux depuis ce fichier
# (src/config.py -> src -> racine projet)
PROJECT_ROOT_DIRECTORY: Path = Path(__file__).resolve().parent.parent


class ApplicationSettings(BaseSettings):
    """
    Configuration globale de l'application : ingestion + chaîne RAG.

    Lit en priorité les variables d'environnement, puis le fichier `.env`,
    puis les valeurs par défaut définies ici. Tous les chemins sont
    automatiquement résolus en chemins absolus relatifs à la racine projet.

    Attributes (ingestion):
        pdf_source_directory: Dossier qui contient les PDF à ingérer.
        embedding_model_name: Identifiant HuggingFace du modèle d'embedding.
        chunk_size_in_tokens: Taille MAX d'un chunk en tokens du modèle
            d'embedding. Doit rester < fenêtre du modèle (256 pour MiniLM).
        chunk_overlap_in_tokens: Recouvrement entre chunks consécutifs.
        chroma_persist_directory: Dossier de persistance Chroma sur disque.
        chroma_collection_name: Nom de la collection Chroma.

    Attributes (chaîne RAG):
        retriever_top_k: Nombre de chunks à remonter pour chaque question.
            Plus = plus de contexte mais plus de tokens dans le prompt.
        ollama_model_name: Nom du modèle Ollama (doit être pull au préalable).
        ollama_base_url: URL du serveur Ollama (localhost par défaut).
        ollama_temperature: Température de sampling du LLM. 0 = déterministe,
            recommandé pour du RAG factuel ; > 0 = plus créatif mais
            risque d'hallucination plus élevé.

    Raises:
        ValidationError: Si une valeur est manquante ou hors-plage
            (ex: overlap >= chunk_size).
    """

    # ---- Ingestion --------------------------------------------------------

    pdf_source_directory: Path = Field(
        default=Path("data"),
        description="Dossier (relatif à la racine projet) contenant les PDF à ingérer",
    )
    pdf_page_ranges_to_keep: str = Field(
        default="",
        description=(
            "Filtre de pages PDF à garder (1-indexé), format 'N' ou 'N-M' "
            "séparés par des virgules (ex: '4-13,18-36'). Vide = toutes les pages. "
            "S'applique uniformément à tous les PDF du dossier source."
        ),
    )
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Identifiant HuggingFace du modèle de sentence-transformers",
    )
    chunk_size_in_tokens: int = Field(
        default=200,
        gt=0,
        description="Taille max d'un chunk en tokens du modèle d'embedding",
    )
    chunk_overlap_in_tokens: int = Field(
        default=30,
        ge=0,
        description="Recouvrement entre chunks consécutifs en tokens",
    )
    chroma_persist_directory: Path = Field(
        default=Path("chroma_db"),
        description="Dossier (relatif à la racine projet) où Chroma persiste l'index",
    )
    chroma_collection_name: str = Field(
        default="rncp_knowledge_base",
        min_length=3,
        description="Nom de la collection Chroma",
    )

    # ---- Chaîne RAG -------------------------------------------------------

    retriever_top_k: int = Field(
        default=6,
        gt=0,
        le=50,
        description="Nombre de chunks remontés par le retriever par question",
    )
    retriever_search_strategy: Literal["similarity", "mmr"] = Field(
        default="mmr",
        description=(
            "Stratégie de recherche : 'similarity' (top-k pure cosine) ou "
            "'mmr' (Maximum Marginal Relevance, favorise la diversité des "
            "chunks remontés en pénalisant la similarité entre eux)"
        ),
    )
    retriever_fetch_k_before_mmr: int = Field(
        default=20,
        gt=0,
        le=200,
        description=(
            "[MMR uniquement] Nombre de chunks récupérés AVANT le "
            "ré-ordonnancement MMR. Doit être >= retriever_top_k. "
            "Typiquement 3-4x top_k pour donner du choix à MMR."
        ),
    )
    retriever_mmr_lambda: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "[MMR uniquement] Balance entre pertinence et diversité. "
            "0.0 = diversité max, 1.0 = pertinence max (équivalent similarity), "
            "0.5 = équilibre (défaut LangChain)."
        ),
    )
    ollama_model_name: str = Field(
        default="qwen2.5:3b",
        min_length=1,
        description="Modèle Ollama (doit avoir été pull en local)",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="URL du serveur Ollama",
    )
    ollama_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Température LLM (0 = déterministe, recommandé pour RAG)",
    )
    ollama_max_output_tokens: int = Field(
        default=2000,
        gt=0,
        le=32000,
        description=(
            "Limite hard du nombre de tokens générés par appel "
            "(num_predict côté Ollama). Empêche les boucles infinies "
            "des petits modèles qui dégénèrent sur les tâches structurées. "
            "2000 tokens = ~1500 mots, largement assez pour un rapport."
        ),
    )
    ollama_repeat_penalty: float = Field(
        default=1.3,
        ge=1.0,
        le=2.0,
        description=(
            "Pénalité de répétition (repeat_penalty côté Ollama). "
            "1.0 = pas de pénalité, 1.1 = défaut Ollama, "
            "1.3 = recommandé pour qwen2.5:3b sur tâches structurées "
            "(évite que le modèle répète la même phrase à l'infini)."
        ),
    )

    # ---- Mémoire conversationnelle (history-aware RAG) -------------------

    max_history_turns: int = Field(
        default=5,
        ge=0,
        le=50,
        description=(
            "Nombre max de TOURS (paire question/réponse) gardés dans "
            "l'historique. 0 = mémoire désactivée (Q&A simple). Une "
            "valeur trop haute peut saturer la fenêtre de contexte du LLM."
        ),
    )

    # ---- Mode analyse de projet (top_k dédié) ----------------------------

    analysis_retriever_top_k: int = Field(
        default=12,
        gt=0,
        le=50,
        description=(
            "Nombre de chunks remontés en mode 'analyse de projet'. Plus "
            "élevé que le top_k Q&R car une description de projet couvre "
            "plusieurs technos/compétences à la fois et nécessite plus de "
            "matière pour cartographier la couverture."
        ),
    )

    # Configuration du chargement : .env à la racine projet, sensible au préfixe
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT_DIRECTORY / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("pdf_source_directory", "chroma_persist_directory")
    @classmethod
    def resolve_to_absolute_path(cls, raw_path: Path) -> Path:
        """
        Convertit un chemin relatif en chemin absolu résolu depuis la racine projet.

        Permet d'appeler le script depuis n'importe quel cwd sans casser les
        références aux dossiers data/ et chroma_db/.
        """
        if raw_path.is_absolute():
            return raw_path
        return (PROJECT_ROOT_DIRECTORY / raw_path).resolve()

    @field_validator("chunk_overlap_in_tokens")
    @classmethod
    def validate_overlap_strictly_less_than_chunk_size(
        cls, overlap_value: int, validation_info
    ) -> int:
        """
        Garantit que `chunk_overlap_in_tokens < chunk_size_in_tokens`.

        Sans ça, le splitter boucle ou produit des chunks dégénérés.
        """
        chunk_size_value: int | None = validation_info.data.get("chunk_size_in_tokens")
        if chunk_size_value is not None and overlap_value >= chunk_size_value:
            raise ValueError(
                f"chunk_overlap_in_tokens ({overlap_value}) doit être strictement "
                f"inférieur à chunk_size_in_tokens ({chunk_size_value})"
            )
        return overlap_value

    @field_validator("retriever_fetch_k_before_mmr")
    @classmethod
    def validate_fetch_k_at_least_top_k(
        cls, fetch_k_value: int, validation_info
    ) -> int:
        """
        Garantit que `retriever_fetch_k_before_mmr >= retriever_top_k`.

        MMR sélectionne `top_k` chunks parmi les `fetch_k` candidats : si
        fetch_k < top_k, MMR n'a pas assez de candidats à départager.
        """
        top_k_value: int | None = validation_info.data.get("retriever_top_k")
        if top_k_value is not None and fetch_k_value < top_k_value:
            raise ValueError(
                f"retriever_fetch_k_before_mmr ({fetch_k_value}) doit être "
                f">= retriever_top_k ({top_k_value})"
            )
        return fetch_k_value


def load_application_settings() -> ApplicationSettings:
    """
    Charge et retourne une instance unique de ApplicationSettings.

    Encapsule l'instanciation pour permettre de mocker facilement la config
    en test sans toucher aux variables d'environnement globales.

    Returns:
        ApplicationSettings: instance validée et prête à l'emploi.
    """
    return ApplicationSettings()

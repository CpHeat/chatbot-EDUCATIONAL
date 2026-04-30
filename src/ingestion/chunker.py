"""
Étape 2 du pipeline d'ingestion : découpage des `Document` en chunks.

Stratégie utilisée : `RecursiveCharacterTextSplitter` configuré avec le
TOKENIZER du modèle d'embedding, via `from_huggingface_tokenizer`.

Pourquoi cette approche (vs. mesure en caractères) :
    - La fenêtre d'un modèle d'embedding est exprimée en tokens, pas en
      caractères. Mesurer la taille des chunks en tokens du tokenizer
      cible garantit qu'aucun chunk ne sera tronqué silencieusement par
      le modèle au moment de l'embedding.
    - Pour `all-MiniLM-L6-v2`, la fenêtre max est 256 tokens : on cible
      typiquement 200 / 30 (size / overlap) pour laisser une marge.

Le splitter reste "récursif" : il essaie d'abord de couper sur les
séparateurs naturels (paragraphes `\\n\\n`, lignes `\\n`, espaces, puis
caractères) pour préserver autant que possible la structure du texte.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer


def build_token_aware_recursive_text_splitter(
    embedding_model_name: str,
    chunk_size_in_tokens: int,
    chunk_overlap_in_tokens: int,
) -> RecursiveCharacterTextSplitter:
    """
    Construit un `RecursiveCharacterTextSplitter` qui mesure ses chunks en
    tokens du modèle d'embedding fourni.

    On télécharge (ou récupère depuis le cache HuggingFace local) le
    tokenizer du modèle d'embedding, puis on l'injecte dans le splitter
    via `from_huggingface_tokenizer`. Résultat : `chunk_size` et
    `chunk_overlap` sont interprétés en tokens, pas en caractères.

    Args:
        embedding_model_name: Identifiant HuggingFace du modèle dont on
            réutilise le tokenizer (typiquement le même modèle qui servira
            ensuite à calculer les embeddings).
        chunk_size_in_tokens: Taille MAX d'un chunk en tokens.
        chunk_overlap_in_tokens: Recouvrement entre chunks consécutifs.
            Doit être strictement inférieur à `chunk_size_in_tokens`.

    Returns:
        RecursiveCharacterTextSplitter prêt à splitter des `Document`s.

    Raises:
        OSError: si le tokenizer ne peut pas être téléchargé/chargé
            (typiquement : pas de réseau au premier run et cache vide).
    """
    # Charge le tokenizer du modèle d'embedding. AutoTokenizer choisit
    # automatiquement la bonne classe (BERT WordPiece pour all-MiniLM-L6-v2).
    # Au 1er run le tokenizer est téléchargé et caché par HuggingFace ;
    # aux runs suivants c'est instantané.
    tokenizer = AutoTokenizer.from_pretrained(embedding_model_name)

    # `from_huggingface_tokenizer` configure le splitter pour utiliser
    # `tokenizer.encode(text)` comme `length_function`. Les paramètres
    # `chunk_size` et `chunk_overlap` sont donc interprétés en tokens.
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer=tokenizer,
        chunk_size=chunk_size_in_tokens,
        chunk_overlap=chunk_overlap_in_tokens,
        # Conserve l'index du chunk dans le document source : très utile
        # pour le debug et pour afficher la position d'un passage retrouvé.
        add_start_index=True,
    )


def split_documents_into_token_sized_chunks(
    documents_to_split: list[Document],
    embedding_model_name: str,
    chunk_size_in_tokens: int,
    chunk_overlap_in_tokens: int,
) -> list[Document]:
    """
    Découpe une liste de `Document` en chunks de taille bornée en tokens.

    Wrapper haut-niveau autour de `build_token_aware_recursive_text_splitter`
    qui combine la construction du splitter et le découpage. Les métadonnées
    de chaque `Document` source (notamment `source` et `page`) sont
    automatiquement propagées sur chaque chunk produit.

    Args:
        documents_to_split: documents source à découper (typiquement la
            sortie de `load_all_pdf_documents_from_directory`).
        embedding_model_name: identifiant HuggingFace du modèle dont le
            tokenizer définit la "taille en tokens".
        chunk_size_in_tokens: taille max d'un chunk en tokens.
        chunk_overlap_in_tokens: recouvrement entre chunks en tokens.

    Returns:
        Liste plate de `Document` (chunks), chacun avec les métadonnées
        héritées du document source + `start_index` (offset caractère
        dans le document source).
    """
    text_splitter: RecursiveCharacterTextSplitter = (
        build_token_aware_recursive_text_splitter(
            embedding_model_name=embedding_model_name,
            chunk_size_in_tokens=chunk_size_in_tokens,
            chunk_overlap_in_tokens=chunk_overlap_in_tokens,
        )
    )

    # `split_documents` (vs. `split_text`) propage automatiquement les
    # métadonnées : chaque chunk garde le `source` et `page` du Document parent.
    return text_splitter.split_documents(documents_to_split)

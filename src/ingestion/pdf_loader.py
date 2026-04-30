"""
Étape 1 du pipeline d'ingestion : chargement des PDF en `Document` LangChain.

Ce module encapsule l'utilisation de `PyMuPDFLoader` (langchain-community,
parser sous-jacent : pymupdf alias "fitz") qui parse un PDF page par page.
Chaque page devient un `Document` LangChain distinct, avec les métadonnées
suivantes ajoutées automatiquement :
    - `source` : chemin absolu du PDF d'origine
    - `page` : numéro de page (0-indexé)
    - + d'autres métadonnées spécifiques pymupdf (auteur, titre, etc.)

Pourquoi PyMuPDF plutôt que pypdf : pypdf casse l'extraction d'espaces sur
les PDF avec polices custom (typique des fiches officielles, ex: RNCP)
et produit du texte avec mots collés type "selonlaméthodeprésentée".
PyMuPDF reconstruit correctement les espaces à partir des positions
géométriques des glyphes.

Le découpage en chunks plus fins se fait dans une étape ultérieure
(cf. `chunker.py`) ; ici on se contente de transformer les bytes du PDF
en texte structuré.
"""

from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document


def load_all_pdf_documents_from_directory(
    pdf_source_directory: Path,
) -> list[Document]:
    """
    Charge tous les PDF présents dans `pdf_source_directory` en `Document`s.

    Pour chaque PDF trouvé (extension `.pdf`, non récursif), produit un
    `Document` par page. Les documents de tous les PDF sont concaténés dans
    une seule liste retournée. L'ordre est : PDF triés alphabétiquement,
    puis pages dans l'ordre du document.

    Args:
        pdf_source_directory: Dossier qui contient les PDF à charger.
            Doit exister et être un dossier (sinon `FileNotFoundError`).

    Returns:
        list[Document]: une liste plate de tous les `Document` (1 par page,
        tous PDF confondus). Chaque `Document` a en métadonnées au minimum
        `source` (chemin du PDF) et `page` (index 0-based).

    Raises:
        FileNotFoundError: si le dossier n'existe pas.
        NotADirectoryError: si le chemin existe mais n'est pas un dossier.
        ValueError: si le dossier ne contient aucun PDF.
    """
    # Vérifie l'existence et le type du chemin source : on échoue tôt avec un
    # message clair plutôt que de laisser remonter une erreur cryptique
    if not pdf_source_directory.exists():
        raise FileNotFoundError(
            f"Dossier source PDF introuvable : {pdf_source_directory}"
        )
    if not pdf_source_directory.is_dir():
        raise NotADirectoryError(
            f"Le chemin n'est pas un dossier : {pdf_source_directory}"
        )

    # Liste tous les PDF du dossier (non récursif), triés pour avoir un ordre
    # déterministe entre les exécutions (utile pour les logs et les tests)
    pdf_file_paths: list[Path] = sorted(pdf_source_directory.glob("*.pdf"))

    if not pdf_file_paths:
        raise ValueError(
            f"Aucun fichier .pdf trouvé dans {pdf_source_directory}"
        )

    # Pour chaque PDF, on instancie un loader et on ajoute ses Documents
    # à la liste finale. PyMuPDFLoader produit un Document par page.
    all_loaded_documents: list[Document] = []
    for pdf_file_path in pdf_file_paths:
        loader = PyMuPDFLoader(str(pdf_file_path))
        # `loader.load()` charge tout en mémoire ; pour ce projet pédagogique
        # avec ~1 Mo de PDF c'est largement suffisant. Pour des corpus plus
        # gros, on basculerait sur `loader.lazy_load()` (générateur).
        documents_for_current_pdf: list[Document] = loader.load()
        all_loaded_documents.extend(documents_for_current_pdf)

    return all_loaded_documents

"""
Filtre de pages pour l'ingestion PDF.

Permet de ne garder qu'un sous-ensemble des pages d'un PDF en amont du
chunking. Utile pour :
    - éliminer des pages-template répétées qui polluent le retriever
      (ex: formulaires vides, fiches de garde, mentions légales),
    - cibler une section précise d'un long document,
    - exclure des pages avec du contenu mal extrait (images, scans).

Format de la spec : chaîne style `"4-13,18-36,42"` (pages 1-indexées,
comme dans un lecteur PDF humain). Les pages sont converties en interne
en indices 0-indexés pour matcher la métadonnée `page` de LangChain.

Spec vide ou `None` => aucun filtrage (toutes les pages gardées).
"""

from langchain_core.documents import Document


def parse_one_based_page_ranges_specification(
    page_ranges_specification: str,
) -> set[int]:
    """
    Parse une spec de pages style `"4-13,18-36,42"` en un set d'entiers 1-based.

    Accepte :
        - chaînes vides => set vide (= "garder toutes les pages" en aval)
        - pages uniques : `"42"` -> `{42}`
        - intervalles : `"4-13"` -> `{4, 5, 6, ..., 13}` (bornes incluses)
        - listes mixtes : `"4-13,18-36,42"` -> set fusionné
        - espaces autour des éléments : `" 4 - 13 , 18 "` -> idem

    Args:
        page_ranges_specification: chaîne brute (ex. depuis `.env`).

    Returns:
        set[int]: ensemble des numéros de pages 1-indexés à garder.
            Set vide si la spec est vide (= aucun filtrage à appliquer).

    Raises:
        ValueError: si la spec est mal formée (ex: range inversé, non-nombre).
    """
    # Spec absente / vide => convention : "pas de filtre" -> set vide
    if page_ranges_specification is None or not page_ranges_specification.strip():
        return set()

    one_based_pages_to_keep: set[int] = set()
    # Découpe sur les virgules : chaque token est soit "N", soit "N-M"
    for raw_page_token in page_ranges_specification.split(","):
        page_token: str = raw_page_token.strip()
        if not page_token:
            # Tolère les virgules en trop (ex: "4-13,,18-36")
            continue

        if "-" in page_token:
            # Intervalle "N-M" : on parse les deux bornes et on génère
            # toutes les pages incluses entre les deux.
            range_start_str, range_end_str = page_token.split("-", maxsplit=1)
            range_start: int = int(range_start_str.strip())
            range_end: int = int(range_end_str.strip())
            if range_start > range_end:
                raise ValueError(
                    f"Range de pages inversé : '{page_token}' "
                    f"(début {range_start} > fin {range_end})"
                )
            # `range(start, end+1)` car on veut les bornes incluses
            one_based_pages_to_keep.update(range(range_start, range_end + 1))
        else:
            # Page unique
            one_based_pages_to_keep.add(int(page_token))

    return one_based_pages_to_keep


def filter_documents_by_one_based_pages_to_keep(
    loaded_documents: list[Document],
    one_based_pages_to_keep: set[int],
) -> list[Document]:
    """
    Filtre une liste de `Document` pour ne garder que les pages spécifiées.

    Convention de numérotation :
        - `one_based_pages_to_keep` est en 1-indexé (UX humaine).
        - La métadonnée `page` produite par PyMuPDFLoader est en 0-indexé.
        - On convertit donc à la volée : page humaine N <=> metadata page N-1.

    Si `one_based_pages_to_keep` est un set vide, retourne la liste
    inchangée (convention : "pas de filtre").

    Args:
        loaded_documents: documents chargés par le PDF loader (1 par page).
        one_based_pages_to_keep: pages à garder, en 1-indexé.

    Returns:
        list[Document] filtrée. L'ordre relatif est préservé.
    """
    # Pas de filtre demandé : on retourne la liste telle quelle pour éviter
    # une copie inutile sur de gros corpus.
    if not one_based_pages_to_keep:
        return loaded_documents

    # Convertit le set 1-indexé en set 0-indexé pour matcher les métadonnées
    # produites par PyMuPDFLoader (qui numérote les pages à partir de 0).
    zero_based_pages_to_keep: set[int] = {
        page_number - 1 for page_number in one_based_pages_to_keep
    }

    # On ne garde que les Documents dont la métadonnée `page` est dans le set.
    # Si un Document n'a pas de métadonnée `page` (cas improbable mais on est
    # défensif), il est exclu — mieux vaut un faux négatif qu'un crash.
    return [
        document
        for document in loaded_documents
        if document.metadata.get("page") in zero_based_pages_to_keep
    ]

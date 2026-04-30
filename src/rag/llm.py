"""
Composant 3 de la chaîne RAG : le LLM.

Factory pour instancier un client `ChatOllama` connecté au serveur Ollama
local. `ChatOllama` est un `Runnable` LangChain : il supporte `.invoke()`
(synchrone, blocking) et `.stream()` (génératif, token par token), ce qui
permet de l'utiliser à l'identique dans une chaîne LCEL avec ou sans
streaming.

Pré-requis runtime :
    - Le service Ollama tourne (`systemctl status ollama` ou
      `curl http://localhost:11434/api/tags`).
    - Le modèle visé a été pull : `ollama pull <model_name>`.
"""

from langchain_ollama import ChatOllama


def build_chat_ollama_client(
    ollama_model_name: str,
    ollama_base_url: str,
    ollama_temperature: float,
    ollama_max_output_tokens: int,
    ollama_repeat_penalty: float,
) -> ChatOllama:
    """
    Instancie un client `ChatOllama` configurable.

    Le client est paresseux : aucun appel réseau n'a lieu à
    l'instanciation. La première requête vers Ollama charge le modèle
    en RAM (peut prendre quelques secondes la première fois).

    Args:
        ollama_model_name: nom du modèle, exactement comme retourné par
            `ollama list` (ex: "qwen2.5:3b", "llama3.2:3b").
        ollama_base_url: URL HTTP du serveur Ollama. En local par défaut
            sur http://localhost:11434.
        ollama_temperature: température de sampling.
            - 0.0 : déterministe (recommandé pour du RAG factuel).
            - 0.7-1.0 : plus créatif, plus de risque d'hallucination.
        ollama_max_output_tokens: limite hard du nombre de tokens
            générés par appel (`num_predict`). Indispensable avec les
            petits modèles (qwen2.5:3b) qui peuvent boucler à l'infini
            sur des tâches structurées (cf. mode analyse de projet).
        ollama_repeat_penalty: pénalité appliquée aux tokens déjà émis
            récemment (`repeat_penalty`). 1.0 = aucune pénalité,
            1.1 = défaut Ollama, 1.3 = recommandé pour les modèles 3B
            sur tâches longues / structurées.

    Returns:
        ChatOllama: client prêt à être plugué dans une chaîne LCEL.
    """
    # `num_predict` et `repeat_penalty` sont des options Ollama natives,
    # exposées via les paramètres correspondants de `ChatOllama`.
    return ChatOllama(
        model=ollama_model_name,
        base_url=ollama_base_url,
        temperature=ollama_temperature,
        num_predict=ollama_max_output_tokens,
        repeat_penalty=ollama_repeat_penalty,
    )

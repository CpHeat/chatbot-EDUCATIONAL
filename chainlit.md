# Chatbot RAG — Référentiel RNCP

Pose une question en français sur le PDF RNCP indexé.

## Comment ça marche

À chaque question, le système :

1. **Retrouve** les passages pertinents dans le PDF (recherche vectorielle MMR sur Chroma)
2. **Injecte** ces passages comme contexte dans un prompt
3. **Génère** une réponse via Ollama (`qwen2.5:3b`) en streaming

Les **pages source** utilisées s'ouvrent dans un panneau latéral
(clique sur les liens en bas de chaque réponse).

## Stack

- Embeddings : `sentence-transformers/all-MiniLM-L6-v2` (local)
- Vector store : Chroma persistant
- Retriever : MMR (k=6, fetch_k=20, λ=0.5)
- LLM : Ollama `qwen2.5:3b` (CPU, streaming)
- Orchestration : LangChain LCEL

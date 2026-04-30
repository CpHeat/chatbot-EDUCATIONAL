Tokens vs Embeddings
Les tokens sont de petits morceaux d'un texte (mots, caractères) exploitables par un LLM. Ils sont textuels et sont juste un decoupage du texte pour préparer au traitement par le LLM
Les embeddings sont le resultat de la vectorisation de ces tokens. Ils placent les tokens dans un espace multidimensionnel et permettent au LM de comprendre l'espace sémantique et le poids de ces tokens pour les recherches de type RAG

Pourquoi chunkifier ?

Envoyer le document entier implique une dépense élevée en tokens, en particulier sur de gros documents. Chunkifier permet de requeter specifiquement les parties du documents pertinentes pour notre besoin, améliorant la pertinence des reponses, réduisant la latence et les couts.

Quelle taille pour les chunks ?

La taille du chunk doit permetre de contenir suffisemment de contexte pour permettre des recherches pertinentes et alimenter la réponse du LLM, sans dépasser les limites de tokens fixées par les modèles d'embedding (typiquement 512). L'overlapping permet de ne pas perdre trop de contexte du chunk
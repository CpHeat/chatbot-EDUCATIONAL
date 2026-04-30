# Questions Q&R pour la démo

Questions à poser au chatbot en mode **Q&R Référentiel** pendant la
soutenance. Couvrent un éventail de cas (factuelle simple, question
multi-tours, question hors-référentiel).

## 1. Question factuelle simple — couverture du référentiel

> Quels sont les blocs de compétences du titre RNCP Développeur IA ?

**Attendu** : 3 blocs (Données / Modèles & Services IA / MLOps), avec
les codes C1-C5, C6-C13, C14-C21.

## 2. Question ciblée — un bloc précis

> Que comprend le bloc 2 « Intégrer des modèles d'IA » ?

**Attendu** : description des compétences C6 à C13 du référentiel.

## 3. Suivi avec pronom — démo de la mémoire history-aware

Posée APRÈS la question 2 :

> Et quels sont les critères d'évaluation pour la C7 ?

**Attendu** : la question est reformulée en standalone via le LLM (la
reformulation s'affiche dans le footer du message), puis le bot répond
sur les critères de la compétence C7. La reformulation doit ressembler à
« Quels sont les critères d'évaluation de la compétence C7 du Bloc 2
du titre RNCP 37827 ? ».

## 4. Question hors-référentiel — démo du garde-fou

> Quel est le langage de programmation préféré de Linus Torvalds ?

**Attendu** : « Je ne dispose pas de cette information dans le document
fourni. » Le bot ne doit PAS halluciner — c'est le rôle du prompt
système avec les règles strictes.

## 5. Question vague volontairement — démo de la robustesse

> Parle-moi un peu de la certification

**Attendu** : le bot répond avec ce qu'il a, sans inventer. La réponse
sera correcte mais courte (le retriever remonte du contexte général).

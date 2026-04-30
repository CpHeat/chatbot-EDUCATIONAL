# Projets exemples pour la démo

Trois descriptions de projets à coller en mode **Analyse de projet RNCP**
dans Chainlit. Couvrent un spectre du complet → basique → vague pour
montrer la robustesse de l'outil en soutenance.

| Fichier | Profil | Attendu |
|---|---|---|
| [`projet_complet.txt`](./projet_complet.txt) | Stack ML production complète | Couverture large (~10 compétences C-codes) |
| [`projet_basique.txt`](./projet_basique.txt) | POC notebook + script | Couverture partielle, manques explicites côté MLOps |
| [`projet_vague.txt`](./projet_vague.txt) | Description floue volontairement | Le bot doit signaler l'imprécision plutôt qu'inventer |

## Usage

1. Ouvre l'UI Chainlit (`uv run chainlit run app_chainlit.py`).
2. Au démarrage, sélectionne **"Analyse de projet RNCP"**.
3. Copie/colle le contenu d'un fichier dans l'input.
4. Le bot produit le rapport markdown (compétences couvertes / manquantes / recommandations).

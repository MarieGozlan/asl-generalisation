# Mettre le projet sur GitHub et travailler à trois

## Première fois (une seule personne de l'équipe)

1. Sur https://github.com : **New repository**, nom `asl-generalisation`, privé ou public, **sans** README
   (le projet en a déjà un).
2. Dézippez `asl-generalisation.zip`, ouvrez le dossier dans VS Code, puis dans le terminal :

```bash
git init
git add .
git commit -m "Code initial du projet ASL"
git branch -M main
git remote add origin https://github.com/<votre-compte>/asl-generalisation.git
git push -u origin main
```

3. Sur GitHub : **Settings > Collaborators**, ajoutez les deux autres membres.

`data/` et les fichiers `*.pt` (poids des modèles) sont exclus par `.gitignore` : la consigne du cours
demande de ne mettre ni les données ni les checkpoints dans le dépôt.

## Pour les autres membres

```bash
git clone https://github.com/<compte>/asl-generalisation.git
```

## Au quotidien

```bash
git pull                     # récupérer le travail des autres
# ... modifications ...
git add .
git commit -m "Ce qui a changé"
git push
```

## Avec Colab

Dans la première cellule du notebook, renseignez `REPO_URL`. Si le dépôt est privé, Colab vous demandera de
vous identifier : utilisez un jeton GitHub (Settings > Developer settings > Personal access tokens), que vous
saisissez vous-même. Les résultats sont écrits dans votre Drive (`projet_asl/runs`) ; copiez dans le dépôt le
dossier `runs/_synthese/` (tableaux et figures) et les `results.json`, pas les `model.pt`.

## Rendu final

Envoyer au prof le PDF du rapport et **le lien du dépôt**.

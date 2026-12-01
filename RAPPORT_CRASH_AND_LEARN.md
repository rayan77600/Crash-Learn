# Rapport d’analyse de Crash & Learn Grand Prix

1er décembre 2026

Le dossier fournit un simulateur de course basé sur F1TENTH, des tests et des outils d’enregistrement et de relecture. Le volet apprentissage se limite à une collecte de transitions dans `rl_env.py`. Il manque une boucle d’entraînement, une politique apprise et une soumission ONNX. Les écarts les plus importants concernent l’adhérence attendue par le test T08, la relecture du nouvel enregistrement et le chargement d’un même pilote pour plusieurs voitures.

## Fonctionnement du simulateur

| Composant | Rôle |
| --- | --- |
| [env_simulation.py](env_simulation.py) et [moteur F1TENTH](gym/f110_gym/envs/) | Dynamique des véhicules, LiDAR, collisions, progression, chronométrage et classement. |
| [demo.py](demo.py) | Lance une course de démonstration avec un agent local ou une commande de secours sinusoïdale. |
| [sim_recorder.py](sim_recorder.py) et [viz_replay.py](viz_replay.py) | Enregistrent les trajectoires et la télémétrie en NPZ, puis les affichent ou les exportent en vidéo. |
| [agent_loader.py](agent_loader.py) et [verify_submission.py](verify_submission.py) | Chargent les pilotes et vérifient le format d’une soumission. |
| [rl_env.py](rl_env.py) | Construit l’état et la récompense, stocke des transitions et prépare un lot PyTorch. |

Une course accueille de **1 à 4 voitures**. Le pilote choisit une action toutes les **50 ms** et le moteur effectue cinq sous-pas physiques de 10 ms entre deux décisions. L’observation expose 100 mesures LiDAR sur 360°, la vitesse, le braquage, la progression, les tours, le rang et les adversaires dans le repère du véhicule. Les commandes sont une **vitesse cible de −2 à 10 m/s** et un **braquage de −0,4189 à +0,4189 rad**. [Paramètres et API du simulateur](env_simulation.py)

Le moteur additionne la progression de chaque voiture depuis sa propre position de départ et la déclare arrivée après trois tours. Un contact mural arrête la voiture et restaure sa pose précédente. Un abandon, appelé DNF, survient lors d’une sortie de piste ou après environ quatre secondes sans amélioration de la progression maximale. L’enregistreur applique aussi son propre objectif de tours, fixé à deux par défaut. [Règles de course](env_simulation.py) · [Objectif de l’enregistreur](sim_recorder.py)

## Épisode fourni

| Indicateur | Valeur mesurée |
| --- | --- |
| Voiture et durée | `Car_0`, 185 pas à 20 Hz, soit 9,25 s |
| Vitesse maximale | 2,00 m/s |
| Résultat | Abandon au pas 185, zéro tour terminé |
| Progression finale | 3,80 % du premier tour |
| Adhérence et LiDAR | Adhérence à 1,0 sur tout l’épisode, distances entre 0,1 m et 15 m |

Les commandes enregistrées correspondent au contrôleur de secours, qui vise 2 m/s avec un braquage sinusoïdal. La voiture avançait encore à 1,96 m/s au pas 184, et sa progression maximale a augmenté au cours des 80 derniers pas. Ces observations concordent avec une **sortie de piste** selon la logique actuelle du moteur. Le NPZ contient le statut d’abandon sans champ indiquant sa cause ni les contacts muraux. La vidéo a été décodée sur 185 images et la capture PNG a été vérifiée. [Données NPZ](recordings/episode_0001.npz) · [Vidéo MP4](recordings/episode_0001.mp4) · [Capture PNG](recordings/episode_0001_snapshot.png)

## Constats techniques

| Priorité | Constat | Conséquence |
| --- | --- | --- |
| Haute | `_update_friction()` prépare un dictionnaire local sans l’appliquer au moteur. Le test T08 force le compte à rebours à un pas et attend une baisse sous 1,0. [Moteur](env_simulation.py#L771) · [Test T08](test_contract.py#L156) | L’adhérence reste à 1,0. Le test est voué à échouer s’il atteint cette assertion. Il faut trancher entre adhérence fixe et variable avant d’aligner le code et le test. |
| Haute | Le service `recorder` écrit `/app/episode.npz`, tandis que `replay` cherche des fichiers `episode_*.npz` dans `/app/recordings/`. [Compose](docker-compose.yml#L63) · [Sélection du replay](viz_replay.py#L53) | Sans `--npz`, une relecture peut ouvrir l’épisode fourni alors qu’un nouvel épisode vient d’être enregistré. |
| Haute | Le guide annonce le self-play multi-voitures depuis une soumission à plat. Le chargeur n’accepte cette structure que si une seule voiture est demandée. [Guide](INSTRUCTIONS.md#L128) · [Chargeur](agent_loader.py#L176) | Le lancement échoue avec `--submission` explicite et plusieurs voitures. En découverte implicite, l’enregistreur peut continuer avec la commande de secours après avoir signalé l’erreur. |
| Moyenne | La découverte retourne 24 noms, dont `Mexico City`. Ses fichiers portent le préfixe `MexicoCity`, identique à celui du dossier homonyme, alors que le chargeur construit le préfixe à partir du nom du dossier. [Découverte](env_simulation.py#L121) · [Résolution des fichiers](env_simulation.py#L1155) | 23 dossiers nommés correspondent à la convention de chargement, en plus de la carte `example`. La documentation annonce 26 circuits. |
| Moyenne | `--model` ouvre une session ONNX, mais le pilote direct ne l’utilise que sous `--controller onnx`, avec 103 valeurs en entrée. [Préparation de l’entrée](sim_recorder.py#L113) · [Sélection du pilote](sim_recorder.py#L220) | Un modèle passé seul peut être chargé sans piloter la voiture. Un modèle à 102 entrées issu du prétraitement de `rl_env.py` nécessite une adaptation via `agent.py`. |
| Moyenne | En changeant de circuit après la création du simulateur, `_rebuild_waypoints_from_csv()` recharge la ligne centrale et réinitialise les largeurs aux valeurs par défaut. La création initiale lit aussi les largeurs du CSV. [Chargement initial](env_simulation.py#L338) · [Changement de circuit](env_simulation.py#L1271) | Le seuil de sortie de piste peut dépendre de l’ordre dans lequel les cartes ont été chargées. |

Le chargeur exécute `agent.py` dans le processus de simulation. Le contrôle des imports du validateur est une vérification de format. Pour évaluer des soumissions tierces, prévoir un environnement isolé sans accès en écriture au dossier hôte. [Chargement de l’agent](agent_loader.py#L85) · [Vérification des imports](verify_submission.py#L35) · [Montage Compose](docker-compose.yml#L34)

## État de l’apprentissage

`rl_env.py` forme un vecteur de **102 valeurs** avec le LiDAR, la vitesse et le braquage. Il joue 20 pas à vitesse cible fixe de **3 m/s** en tirant au hasard parmi trois angles de braquage, puis convertit cinq transitions en tenseurs. La récompense combine `100 × progress_delta`, un bonus de 10 par événement `lap_complete` et des pénalités de 1 pour un mur, 2 pour un contact véhicule et 5 pour la stagnation. Le script s’arrête après l’échantillonnage et l’affichage du lot. [Collecte et récompense](rl_env.py)

Deux choix affectent directement le futur entraînement. À vitesse cible toujours positive, le pilote ne peut pas commander la marche arrière pour se dégager d’un mur abordé de face. De plus, `compute_done()` utilise la stagnation ou la fin de la course entière. En multi-voitures, une sortie de piste individuelle peut donc laisser la transition marquée comme non terminale pendant que d’autres roulent. Le statut individuel `agent_status` permet de traiter l’arrivée et l’abandon d’un pilote, tandis qu’une limite de pas relève de la troncature de l’épisode. Le bonus du dernier tour mérite aussi une vérification, puisque `lap_complete` est masqué dès que la voiture passe au statut arrivé. [Fin d’épisode actuelle](rl_env.py#L38) · [Télémétrie du moteur](env_simulation.py#L963)

La première étape consiste à définir les actions, dont une marche arrière, et la fin d’épisode individuelle, puis à mesurer un contrôleur de référence sur plusieurs circuits avant d’entraîner le modèle. Pour comparer les pilotes, suivre en priorité le taux de tours terminés, la progression avant abandon et le temps au tour. À la soumission, `Agent.predict(obs, info)` doit renvoyer `(vitesse_cible, braquage)` avec deux `float` Python. Le validateur attend `agent.py`, `model.onnx` et un opset ONNX inférieur ou égal à 17. Le sujet de projet indiqué par le guide, qui précise les règles complètes de livraison, est absent au chemin référencé. [Contrat de soumission](INSTRUCTIONS.md#L128) · [Validateur](verify_submission.py)

## Vérifications réalisées

Les **27 fichiers Python** ont été analysés syntaxiquement, les instructions Markdown et PDF ont été comparées et `docker compose config` a validé la configuration des quatre services. Les données de l’épisode existant ont été lues directement. Le moteur Docker Desktop Linux était inaccessible lors du contrôle. La construction de l’image, la démo et les **22 cas de test déclarés** (17 de contrat et 5 d’intégration) n’ont pas été exécutés. [Configuration](docker-compose.yml) · [Tests de contrat](test_contract.py) · [Tests d’intégration](test_integration.py)

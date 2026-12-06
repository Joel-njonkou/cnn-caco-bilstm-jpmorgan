# Prévision à 20 séances — JPM (BiLSTM, PyTorch)

Origine : close du 2026-12-04, 317.85 USD. Variation cumulée prédite à 20 séances :
+33.4%.

Test intact 2022-2026 (modèle PyTorch d'avant réentraînement) : MAE 7.41 USD
contre 7.57 USD pour la persistance ; direction 20 j
58.1%. Écart modèle/persistance : la fourchette complète est
dans la section « Évaluation » plus haut.

La traonctoire complète (20 jours, bandes 90 %) est dans `prediction_20_jours.csv`, aux côtés de ce
rapport. Les limites sont celles rappelées ici : modèle réentraîné sur toute l'histoire pour la
prévision, métriques hors échantillon issues du modèle d'avant réentraînement, dates en jours ouvrés
sans retrait des fériés NYSE, bandes issues de la dispersion passée des erreurs.

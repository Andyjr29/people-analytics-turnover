# Synthèse exécutive : prévention du turnover

## Résultats
| Indicateur | Résultat | Objectif |
|---|---|---|
| ROC-AUC test | 0,800 (IC95 0,721 à 0,874) | > 0,85 : **non atteint** |
| ROC-AUC validation croisée | 0,843 | |
| Rappel / précision | 62% / 44% | |
| Seuil coût-sensible (score) | 0,22 | |
| Gain net simulé / an (1 000 salariés) | 980 812 € | |
| Turnover simulé | 20,4 % | 18 % : **non atteint** |

Hypothèses : turnover 25%, 50 000 € par départ, action à 5 000 €, 30% de succès (à valider avec les RH).

## Plan d'action à 3 mois
| Levier | Personnes / 1 000 | Départs évités (estim.) | Solde | Décision |
|---|---|---|---|---|
| Réduire les heures sup | 144 | 47,4 | 2 372 298 € | Piloter |
| Revue de carrière / promotion | 93 | 10,6 | 529 615 € | Piloter |
| Augmentation ciblée +10 % | 197 | 0,9 | -728 971 € | Ne pas généraliser |

Solde hors coût d'organisation. Mois 1 : grille salariale et données internes, groupes témoins. Mois 2 : pilotes. Mois 3 : revue d'équité et premiers indicateurs ; turnover à suivre à 6 et 12 mois.

## Limites, RGPD et équité
- Dataset IBM HR **fictif**, sans dates : la détection à 3 mois n'est pas validée.
- Benchmark salarial : grille de salaires **fictive**.
- Associations observées, sans preuve causale ; le levier mobilité n'est pas exploitable.
- Équité, écarts de détection (TPR) entre groupes : Gender 0,02, Age 0,45, MaritalStatus 0,26.
- `Age`, `Gender`, `MaritalStatus` exclus du modèle, mais des proxies subsistent.
- RGPD avant données réelles : base légale, information des salariés, AIPD, accès restreint, décision humaine, audit périodique.

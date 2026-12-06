# Base de Connaissances Normative

> **DISCLAIMER / SOURCE** : base de connaissances **interne** (résumé). Les normes citées (ISO/EN/IPC/UL/VDA/JEDEC…) et **tous les chiffres** sont à **vérifier** contre le **texte officiel** + **édition** en vigueur. **Pas une source juridique**, pas un avis qualité certifié. Validation humaine qualité requise. — Sentinex Vision QC

## CATÉGORIE : BOTTLE (Verre & Emballage)

### Norme EN ISO 7458 — Résistance aux chocs des bouteilles en verre
- Tout éclat ou fissure visible sur le goulot, le corps ou le fond constitue un défaut CRITIQUE.
- Tolérance zéro pour les défauts de type contamination visible (corps étranger, résidu).
- Défaut broken_large (> 5 mm) : REBUT IMMÉDIAT. Risque de blessure opérateur et contamination produit.
- Défaut broken_small (< 5 mm) : REBUT. Risque de micro-éclats dans le produit.
- Défaut contamination : REBUT. Non-conformité alimentaire ou pharmaceutique.
- Action requise : Éjecter la pièce, alerter le responsable ligne, purger les 10 pièces précédentes.

### Norme ISO 9001:2015 — Système de Management de la Qualité
- Toute non-conformité doit être enregistrée avec un ID unique et horodatée.
- Le rapport de non-conformité doit inclure : ID pièce, type de défaut, score d'anomalie, action corrective.

---

## CATÉGORIE : CABLE (Faisceaux Électriques)

### Norme IPC-A-620E — Exigences et Acceptation des Assemblages de Câblage
- Classe 3 (Électronique critique) : Tolérance zéro sur les fils dénudés ou coupés.
- Défaut cut_inner_insulation : REBUT. Risque de court-circuit et incendie.
- Défaut cut_outer_insulation : REBUT. Protection électrique compromise.
- Défaut missing_wire : REBUT IMMÉDIAT. Connexion électrique incomplète.
- Défaut missing_cable : REBUT IMMÉDIAT. Sous-ensemble incomplet.
- Défaut bent_wire : REVIEW. Inspection visuelle complémentaire requise.
- Défaut cable_swap : REVIEW. Vérification de la continuité électrique obligatoire.
- Défaut poke_insulation : REVIEW. Test de rigidité diélectrique recommandé.
- Action requise pour REBUT : Isolation immédiate de la pièce, traçabilité du lot, analyse des causes.

### Norme UL 758 — Câbles d'Équipement Électrique
- Épaisseur d'isolation minimale : 0.4 mm. Tout amincissement visible → REVIEW obligatoire.

---

## CATÉGORIE : LEATHER (Maroquinerie & Sellerie)

### Norme EN ISO 17235 — Cuir : Détermination de la Souplesse
- Défaut cut : REBUT. Toute coupure traversante compromet la résistance mécanique.
- Défaut fold : REVIEW. Pli permanent réduisant l'esthétique. Acceptable pour usage intérieur uniquement.
- Défaut poke : REBUT. Perforation visible non intentionnelle.
- Défaut glue : REVIEW. Résidu adhésif. Nettoyage possible si < 5 mm².
- Défaut color : REVIEW. Variation chromatique. Comparaison avec l'échantillon de référence colorimétrique.
- Action requise REBUT : Mise à l'écart pour découpe en pièces secondaires.

### Norme Automobile VDA 6.1 — Qualité Sellerie
- Surface visible (Classe A) : Tolérance zéro défaut > 1 mm. REBUT systématique.
- Surface non visible (Classe B) : Défauts < 3 mm tolérés avec REVIEW.

---

## CATÉGORIE : TRANSISTOR (Composants Électroniques)

### Norme IPC-A-610H — Acceptabilité des Assemblages Électroniques
- Défaut bent_lead : REBUT si déviation > 10° par rapport à l'axe. Risque de mauvais contact.
- Défaut cut_lead : REBUT IMMÉDIAT. Connexion électrique impossible.
- Défaut damaged_case : REBUT. Boîtier fissuré = composant inutilisable.
- Défaut misplaced : REBUT IMMÉDIAT. Composant absent ou inversé = court-circuit garanti.
- Action requise : Vérification de l'orientation par test électrique avant rebut définitif.

### Norme JEDEC JESD22 — Tests de Fiabilité Composants
- Composant endommagé visuellement : Isoler et ne pas soumettre aux tests électriques (risque ESD).

---

## Canaux officiels pour vérification

Les références ci-dessous sont des canaux d'origine, **pas une vérification du texte ni de l'édition applicable** dans ce projet.

| Référence du projet | Organisme émetteur | Canal officiel indicatif | Point à vérifier |
|---|---|---|---|
| ISO 9001:2015 | ISO | https://www.iso.org/ | Édition, statut, périmètre, exigences contractuelles |
| EN ISO 7458 | ISO / CEN | https://www.iso.org/ ; organisme national AFNOR/DIN/BSI | Édition exacte, statut de norme nationale, méthode d'essai |
| IPC-A-620E | IPC | https://www.ipc.org/ | Révision courante, classe de produit applicable, droits/licence |
| UL 758 | UL | https://www.ul.com/ ou https://www.shopulstandards.com/ | Édition, amendements, catégorie et épaisseur applicable |
| EN ISO 17235 | ISO / CEN | https://www.iso.org/ ; organisme national AFNOR/DIN/BSI | Édition exacte, méthode et application du test |
| VDA 6.1 | VDA | https://www.vda.de/ | Édition, protocole qualité et tolérances contractuelles |
| IPC-A-610H | IPC | https://www.ipc.org/ | Révision courante, classe de produit applicable, droits/licence |
| JEDEC JESD22 | JEDEC | https://www.jedec.org/ | Procédure exacte, conditions de test, composants concernés |

### Règles d'usage dans l'application
- Le fichier ci-dessus est une base **interne écrite à la main** ; il n'est ni le texte officiel, ni une source juridique.
- Vérifier sur le canal officiel le numéro, l'édition, la date, les amendements et le périmètre avant toute décision qualité.
- Toute tolérance numérique ou toute action de rebut doit être validée par le responsable qualité et, si nécessaire, par un conseil juridique.
- Une norme harmonisée européenne peut avoir des implications juridiques spécifiques : consulter EUR-Lex, le Journal Officiel et un organisme habilité.
- Les normes peuvent être payantes ou protégées par le droit d'auteur ; utiliser uniquement des copies licenciées.
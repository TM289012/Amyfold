# Amyfold

Amyfold predicts the free-energy contribution that FoldX assigns to each residue in an amyloid fibril. Given a fibril structure in PDB format, the model returns one score per residue position.

Mean FoldX contributions vary among amino acid types. Consequently, some agreement with FoldX can be expected from the amino acid sequence alone. We examined the extent to which information about residue contacts, burial and local geometry improved the predicted ranking of positions within a fibril.

Across 62 fibril structures, the mean within-structure Spearman correlation with FoldX was 0.752 for Amyfold and 0.735 for the residue-identity baseline.

## Using Amyfold

Amyfold was developed for amyloid fibrils with at least three stacked chains. Its performance on globular proteins has yet to be evaluated.

Prediction requires Python and NumPy. The repository includes the [fitted weights](amyfold_v2_weights.json) and an [example fibril structure](6CU7.pdb). Predictions take milliseconds per structure and can be obtained without installing FoldX.

### Command line

```
python amyfold.py 6CU7.pdb
python amyfold.py 6CU7.pdb --csv out.csv
python amyfold.py 6CU7.pdb --top 10
```

By default, Amyfold lists the scores in order of residue number. The `--csv` option writes the results to a file, and `--top 10` lists the ten positions with the most negative predicted contributions.

### Python

```python
from amyfold import predict

scores = predict("6CU7.pdb")
```

The returned dictionary maps each residue number to its one-letter amino acid code and predicted contribution. Under the FoldX sign convention, negative values indicate stabilizing contributions and positive values indicate destabilizing contributions.

## Agreement with FoldX across amyloid fibrils

We calculated the rank correlation between predicted and reference contributions separately for each fibril and averaged the correlations across structures. Each fibril contributed equally to the mean, irrespective of the number of scored positions.

The primary analysis comprised 62 structures divided into 27 protein groups. In each round of cross-validation, we withheld one group and fitted both predictors to the remaining 26 groups.

The Amyloid Explorer release provides 66 `*-residue.pdb` files. Four carry a single distinct value in the Cα B-factor column and therefore no per-residue annotation: 2E8D, 2NAO, 8C50 and 8ENQ. Removing those four leaves the 62 structures analyzed here. No other eligibility rule was applied.

### Contribution of residue identity

For the baseline, we calculated the mean FoldX contribution of each of the 20 amino acid types in the training set. We then assigned this value to every occurrence of the corresponding amino acid in the withheld structures. Two leucines in the same fibril therefore received identical baseline scores even if one was buried and the other exposed to solvent.

| Rank statistic | Residue identity | Amyfold 0.2 | Mean paired difference (95% CI) |
|---|---|---|---|
| Spearman ρ | 0.735 | 0.752 | +0.0173 (−0.0002 to +0.0331) |
| Kendall τ<sub>b</sub> | 0.572 | 0.568 | −0.0039 (−0.0225 to +0.0127) |

Paired differences were calculated within each structure as the correlation for Amyfold minus that for the baseline. The 95% confidence intervals were obtained by resampling the 27 protein groups with replacement, retaining all structures in each sampled group.

Amyfold achieved a higher Spearman correlation in 42 of 62 structures and a higher Kendall correlation in 31 of 62. Both confidence intervals for the paired differences included zero. The lower limit for Spearman ρ is −0.0002, so the interval is decided in its fourth decimal. At 10,000 draws that limit changes sign between seeds, coming out positive in 24 of 100 independent runs, so all intervals reported here use one million draws. We report the effect size and draw no conclusion about which predictor is superior. An identity-only baseline should be reported alongside any agreement with FoldX per-residue values.

The baseline produced a median of 16 distinct scores per structure across a median of 74 positions. We assigned average ranks to tied observations. Assigning distinct ranks to tied observations reduced the mean Spearman correlation for the baseline from 0.735 to 0.731.

### Effect of protein grouping on validation

Of the 62 structures, 52 belonged to 17 named protein families. The remaining ten represented ten distinct proteins. In the primary analysis, we withheld each of these proteins separately, leaving the other nine available for fitting. An earlier analysis withheld all ten together, reducing the number of groups from 27 to 18.

| Predictor | 27 groups (primary) | 18 groups (earlier analysis) |
|---|---|---|
| Amyfold 0.2, 13 features with pairwise products | 0.752 (0.723–0.782) | 0.760 (0.739–0.780) |
| Residue identity | 0.735 (0.706–0.766) | — |
| Linear model with the same 13 features | — | 0.733 (0.713–0.752) |
| Three-term model with fixed weights | — | 0.621 (0.595–0.647) |
| Residue hydropathy | 0.451 (0.411–0.489) | 0.452 (0.411–0.491) |
| Residue burial | 0.204 (0.176–0.232) | 0.202 (0.175–0.231) |

Values are mean within-structure Spearman correlations with 95% confidence intervals. For the fixed-weight, hydropathy and burial comparisons, the scripts report the mean absolute correlation. Dashes indicate estimates that were not reported. In the primary analysis, Spearman correlations were positive in all 62 structures, ranging from 0.486 to 0.910 for Amyfold and from 0.476 to 0.881 for the baseline.

### Evaluation of proteins outside the 17 named families

We fitted the model to the 52 structures from named families and evaluated it on the ten remaining structures. The mean Spearman correlation was 0.770 (95% CI, 0.721–0.818) for these ten structures, compared with a mean of 0.748 for the 52 structures evaluated by cross-validation in the primary analysis.

Correlations ranged from 0.650 for TCERG1 to 0.907 for β-lactoglobulin. The other eight proteins were PI3K, a CHCHD-domain protein, the insulin B chain, LECT2, αA-crystallin, CPEB, eRF3 and a plant α-amylase/trypsin inhibitor.

Although the ten proteins were withheld when fitting the weights, all 62 structures contributed to feature selection. The estimates therefore describe internal validation of the selected model. The small number of withheld proteins further limits generalization to other fibrils.

## Scope of the predictions

Ranking positions within a fibril and ranking fibrils by their overall stability require different comparisons. A shift in all predicted contributions by the same amount within a structure, for example, would leave its residue ranking unchanged but could alter its position relative to other structures.

| Comparison | Result |
|---|---|
| Ranking positions within each fibril | Mean ρ = 0.752 across 62 structures |
| Ranking structures by overall stability | ρ = 0.13 across 62 structures |
| Ranking polymorphs of the same protein by stability | Mean ρ = −0.05 across six families |
| Comparing native and scrambled sequences | The native sequence was favored in 7 of 12 comparisons and outranked all 30 scrambled sequences in 1 of 12 |
| Predicting mutational effects across peptides | ρ = 0.25–0.32 in deep mutational scanning data |

Removing the within-structure normalization of burial reduced the correlation for overall stability from 0.13 to 0.03. The validation supports using Amyfold to rank positions within a given fibril. The accuracy of the absolute free-energy estimates remains uncertain, and systematic errors in the Amyloid Explorer reference values may carry over to the predictions.

The four negative results in this table were obtained during model development and are reported as recorded. Only the first row is recomputed by the validation scripts listed below.

## Association with experimental measurements

Fibril nucleation and the stability of an assembled fibril describe different stages of amyloid formation. We examined how the predicted contributions and residue burial were associated with sensitivity to substitution in nucleation assays of amyloid-β 42 (Aβ42) and islet amyloid polypeptide (IAPP). We defined sensitivity at each position as the mean absolute effect of the substitutions measured at that position.

| Nucleation assay | Burial, Spearman ρ (95% CI) | Amyfold, Spearman ρ |
|---|---|---|
| Aβ42 | +0.586 (+0.348 to +0.742) | −0.197 |
| IAPP | +0.477 (+0.065 to +0.763) | −0.256 |

The confidence intervals for Amyfold included zero in both assays. Across the broader set of nine paired comparisons between burial and the alternative predictors, two intervals for the difference excluded zero. Both involved Aβ42 nucleation. The comparisons included 24 to 32 positions per assay, limiting the precision of the estimates.

The association also depended on the experimental endpoint. McKay et al. reported a Pearson correlation of −0.10 between the Aβ42 nucleation and fibril stability measurements for individual variants. We examined the corresponding association after averaging absolute effects at each position. Across the 40 positions with sufficient coverage in both assays and all three nucleation replicates, the Spearman correlation was −0.064 (95% CI, −0.374 to +0.253).

Ile32 and Met35 showed greater sensitivity in the nucleation assay, whereas Phe4 and Ser8 showed greater sensitivity in the stability assay. The interval for the overall correlation included both positive and negative values.

## Model specification

Amyfold uses 13 features describing residue identity and the local environment of each position. Contacts are defined using an 8 Å cutoff between Cβ atoms, with Cα coordinates used when Cβ is absent. Cβ is a side-chain atom, so the model is not free of side-chain coordinates. What it does not read is any atom beyond Cβ, and therefore any side-chain conformation. The calculation excludes nearby residues in the same chain. Backbone hydrogen bonds are identified using a distance cutoff of 3.5 Å between the amide nitrogen and carbonyl oxygen.

We expanded the 13 features listed below to 104 terms by including all pairwise products and the 13 squared terms. We fitted the coefficients by ridge regression with λ = 50.

### Standardized coefficients of the linear model

To examine the association of each feature with the FoldX reference values, we fitted a separate linear model using the 13 original features. We standardized each feature and the response across 4,710 positions in 62 structures before fitting the model.

| Feature | Standardized coefficient |
|---|---|
| Side-chain volume on burial | −0.325 |
| Proline | −0.233 |
| Hydropathy | −0.208 |
| Hydrophobic contact | −0.193 |
| Aromatic stacking | −0.164 |
| In-register hydrogen-bond ladder | −0.149 |
| Electrostatic contact | −0.121 |
| Side-chain entropy on burial | −0.103 |
| Backbone hydrogen bonds | −0.096 |
| Exposure of apolar residues | −0.006 |
| Glycine | +0.082 |
| Weighted burial | +0.192 |
| Burial of polar residues | +0.229 |

Side-chain volume on burial had the largest negative coefficient, followed by proline and hydropathy. The magnitude of a coefficient depends in part on the relationships among the features, several of which are built from the same residue properties. Although the coefficient for side-chain entropy was −0.103, omitting this feature changed the cross-validated correlation by only 0.0001.

In a separate analysis of the nucleation assays, the association between burial and the effect of substitution polarity differed in direction between Aβ42 (+0.730) and IAPP (−0.915). Only the interval for IAPP excluded zero. Differences in burial and substitution polarity could not be separated in this comparison.

The coefficients describe associations with the FoldX reference values. Their magnitudes alone cannot establish the relative physical contributions of the corresponding interactions to fibril stability.

## Data and reproducibility

The [per-structure score table](per_structure_scores.csv) lists the identifiers, group assignments, numbers of scored positions and signed correlations for both predictors in the primary analysis. The paired confidence intervals in this README were calculated directly from this table, resampling each group with all its associated scores (1,000,000 bootstrap samples, NumPy random seed 37). An independent recalculation from the same table reproduced every figure.

Recalculating the individual scores requires the FoldX-annotated `*-residue.pdb` files from Amyloid Explorer. The repository includes `6CU7.pdb` for the usage examples. The Switch Lab distributes the annotated reference structures separately. Place the files alongside `verify_amyfold.py`, in `./structures`, or specify their location using `AMYFOLD_STRUCTURES`.

The validation scripts use [Amyloid Atlas metadata](atlas.json) and the [protein grouping rules](fam.py) to assign structures to groups. Without the metadata, the scripts may assign each structure to a separate group. The primary analysis should yield 62 structures in 27 groups.

```
AMYFOLD_STRUCTURES=~/amyloid_explorer python verify_amyfold.py
```

| Analysis | Repository files |
|---|---|
| Cross-validation and joint holdout of the ten proteins | [verify_amyfold.py](verify_amyfold.py) |
| Residue-identity, hydropathy and burial comparisons | [identity_baseline.py](identity_baseline.py), [baselines_62.py](baselines_62.py) |
| Signed scores for individual structures | [per_structure_scores.py](per_structure_scores.py) |
| Rank statistics | [robustness_grouped.py](robustness_grouped.py) |
| Agreement between polymorph profiles | [polymorph_partial.py](polymorph_partial.py) |
| Standardized linear coefficients | [verify_coefficients.py](verify_coefficients.py) |
| Reference-state analysis | [leak_bound.py](leak_bound.py), [reference_leak_test.py](reference_leak_test.py), [input manifest](leak_bound_manifest.txt) |
| Experimental comparisons | [fit_vs_transfer.py](fit_vs_transfer.py), [experimental_positions.py](experimental_positions.py), [reliability.py](reliability.py) |

The experimental analyses also require openpyxl and the assay data from the studies cited below. The nucleation comparisons in this README use the merged Aβ42 nucleation score. The earlier analysis in `experimental_positions.py` uses the first replicate.

## Data sources and references

The Switch Lab at VIB–KU Leuven and UT Southwestern provides the standardized fibril structures and FoldX annotations through Amyloid Explorer. Structural records and protein annotations also draw on the Amyloid Atlas (Sawaya, UCLA) and the RCSB Protein Data Bank. Please cite the original data sources when using these reference values.

### Fibril structures and reference energies

- Kyriazis V, Gadhe L, Konstantoulea K, Louros N, Schymkowitz J, Rousseau F (2025). [Amyloid Explorer: a global atlas of amyloid fibril structures and thermodynamic principles](https://doi.org/10.1101/2025.10.15.682595). bioRxiv.
- Louros N, van der Kant R, Schymkowitz J, Rousseau F (2022). [StAmP-DB: a platform for structures of polymorphic amyloid fibril cores](https://doi.org/10.1093/bioinformatics/btac126). Bioinformatics 38, 2636–2638.
- van der Kant R, Louros N, Schymkowitz J, Rousseau F (2022). [Thermodynamic analysis of amyloid fibril structures reveals a common framework for stability in amyloid polymorphs](https://doi.org/10.1016/j.str.2022.05.002). Structure 30, 1178–1189.e3.
- Connor JP, Radford SE, Brockwell DJ (2025). [Structural and thermodynamic classification of amyloid polymorphs](https://doi.org/10.1016/j.str.2025.07.005). Structure 33, 1793–1804.e3.
- Schymkowitz J, Borg J, Stricher F, Nys R, Rousseau F, Serrano L (2005). [The FoldX web server: an online force field](https://doi.org/10.1093/nar/gki387). Nucleic Acids Research 33, W382–W388.

### Experimental measurements

- Seuma M, Faure AJ, Badia M, Lehner B, Bolognesi B (2021). [The genetic landscape for amyloid beta fibril nucleation accurately discriminates familial Alzheimer's disease mutations](https://doi.org/10.7554/eLife.63364). eLife 10, e63364.
- Badia M, Batlle C, Bolognesi B (2026). [Massively parallel quantification of mutational impact on IAPP amyloid formation](https://doi.org/10.1038/s41467-026-70611-z). Nature Communications 17, 4076.
- McKay CE, Deans M, Connor J, Saunders JC, Lloyd C, Radford SE, Brockwell DJ (2025). [Employing deep mutational scanning in the Escherichia coli periplasm to decode the thermodynamic landscape for amyloid formation](https://doi.org/10.1073/pnas.2516165122). Proceedings of the National Academy of Sciences 122, e2516165122.

## License

Amyfold is distributed under the MIT License.

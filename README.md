# amyfold

Fast per-residue stability prediction for amyloid fibril structures.

Takes a fibril PDB, returns a predicted per-residue free-energy contribution for
every position. Runs in milliseconds, needs only numpy, no licence required.

```
python amyfold.py 6CU7.pdb
python amyfold.py 6CU7.pdb --csv out.csv
python amyfold.py 6CU7.pdb --top 10        # 10 most stabilising positions
```

```python
from amyfold import predict
scores = predict('6CU7.pdb')     # {position: (residue, predicted_dG)}
```

Negative means the residue contributes to fibril stability. Positive means the
position is structurally frustrated.

---

## Validation

Leave-one-group-out cross-validation across **62 fibril structures** against
FoldX per-residue ΔG from Amyloid Explorer. To predict any group, the model was
fit on all the others and that group was hidden.

**Two partitions are reported, and they are not interchangeable.** The strict
one holds out each of the **27 proteins** separately. The looser one pools the
ten proteins that have no family-mate into a single "other" group, giving **18
families**. The strict partition is the one the manuscript uses.

| | 27 groups (strict) | 18 families (pooled singletons) |
|---|---|---|
| **amyfold 0.2** (13 features + interactions) | **0.752** [0.730, 0.774] | 0.760 [0.739, 0.780] |
| Same 13 features, fitted linearly | | 0.733 [0.713, 0.752] |
| Residue-identity lookup, no structure | **0.735** [0.713, 0.756] | |
| Unfitted three-term physical model | | 0.621 [0.595, 0.647] |
| Residue hydropathy lookup, no structure | 0.451 [0.411, 0.489] | 0.452 [0.411, 0.491] |
| Burial alone | 0.204 [0.176, 0.232] | 0.202 [0.175, 0.231] |

Positive on **62 of 62** structures under both partitions, and under both
Spearman and Kendall tau-b. Range 0.476 to 0.910.

The arithmetic linking the two: fitting on the 52 structures from named families
gives 0.748 cross-validated and 0.770 on the ten singletons, and
(52 × 0.748 + 10 × 0.770) / 62 = 0.752. The 18-family figure is higher because
pooling the singletons lets each of them be predicted from the other nine.

**On the identity baseline.** A twenty-number lookup of the mean FoldX ΔG per
amino acid, fitted under the same holdout and applied with no coordinates,
reaches 0.735 against this model's 0.752. Resampling the 27 groups, the paired
difference is +0.017 [−0.000, +0.031] under Spearman and −0.004 [−0.022, +0.011]
under Kendall tau-b, so the structural model's advantage is indistinguishable
from zero under both. `per_structure_scores.csv` lists all 62 structures, their
groups and their signed scores, so any of these figures can be recomputed.

Spearman is computed with tied ranks averaged. The lookup produces many ties,
and using ordinal ranks instead moves it from 0.735 to 0.731.

amyfold **0.1** reported 0.722 with 12 linear features, and the unfitted three-term
model 0.636. Both were measured on the earlier 51-structure, 15-family set and are
not comparable to the table above. The baseline rows were recomputed on the full 62
for this release, which is why hydropathy and burial both rose.

### Generalisation to unseen proteins

Leave-one-family-out still allows a related protein into training. Ten of the 62
structures are proteins with no family-mate anywhere in the set:
β-lactoglobulin, PI3K, a CHCHD-domain protein, insulin B chain, LECT2,
αA-crystallin, CPEB, eRF3, a plant α-amylase/trypsin inhibitor and TCERG1.
Fitting only on the 52 structures from the 17 named amyloid families and testing
on those ten:

| | ρ |
|---|---|
| **Ten unrelated proteins, never seen** | **0.770**, 95% CI [0.721, 0.818] |
| Cross-validated on trained families | 0.748 |

No degradation outside the training distribution. Per structure the ten range
from 0.650 (TCERG1) to 0.907 (β-lactoglobulin).

An earlier release of this README reported 0.724 for a similar test on v0.1.
That figure could not be reproduced from any saved output and has been replaced
by the recomputation above, which uses the released v0.2 weights and ships with
the script that produces it.

---

## What it cannot do

Tested and failed. Listed because a tool that only advertises what works is not
trustworthy.

| Task | Result |
|---|---|
| Rank **whole structures** by stability | ρ = 0.13, n = 62, not significant |
| Rank **polymorphs of the same protein** | mean ρ = −0.05 across 6 families |
| Distinguish native sequence from **scrambled** on the same backbone | native wins 7/12; beats all 30 decoys on 1/12 |
| Predict **mutational effects** across peptides | ρ = 0.25-0.32 against deep mutational scanning |

So this ranks positions **within one given structure**. It cannot compare
structures, recognise a native fold, or score variants. Removing the
per-structure burial normalisation was tried as a fix for between-structure
ranking and made it worse (0.13 → 0.03).

Other honest limitations:

- **Not a FoldX replacement.** It reproduces per-residue ranking, not a
  physically decomposed energy.
- **Two published DMS assays of the same peptide disagree about which positions
  matter.** Nucleation of Aβ42 and fibril stability of Aβ42 correlate at −0.041
  (95% CI [−0.361, +0.277]) across all 42 positions. Ile32 and Met35 dominate
  nucleation and are unremarkable for stability; Phe4 and Ser8 are the reverse.
  So there is no single experimental per-position ranking to validate against, and
  anyone benchmarking an amyloid predictor against mutational data should say which
  assay they used.
- **The reference is FoldX, not experiment, and the fit does not transfer.**
  Tested against per-position sensitivity in two deep mutational scans of
  nucleation, burial alone predicts which positions matter (Aβ42 ρ = +0.576
  [+0.328, +0.741]; IAPP ρ = +0.477 [+0.064, +0.760]) while this fitted model's
  intervals span zero in both (−0.182 and −0.256). Against FoldX the ordering is
  reversed: 0.760 for the fit, 0.202 for burial. Tested as a *difference* rather
  than as two separate claims, the gap is significant in only one of six paired
  comparisons, so the supportable statement is that the fit adds nothing
  detectable over burial, not that it is worse. Neither more regularisation nor
  training directly on nucleation recovers an advantage. **Use this as a FoldX
  surrogate, not as a predictor of experimental behaviour.** Run
  `experimental_positions.py` and `fit_vs_transfer.py` to reproduce. Caveats:
  nucleation is kinetic and this predicts a thermodynamic contribution, so the two
  need not agree; n is 24 to 42 positions per system; and only two
  position-resolved nucleation datasets exist, so this is underpowered.
- **All reference values come from one pipeline** (Amyloid Explorer). Systematic
  error there propagates.
- **Feature selection was informed by all 62 structures.** Weights are
  cross-validated; the choice of which features to include is not.
- **Amyloid fibrils only**, ≥ 3 stacked chains. Untested on globular proteins.

---

## Method

Contacts between **Cβ atoms** within 8 Å, excluding near-neighbours in the same
chain. No native side-chain coordinates enter the geometry, so contacts carry no
information about how side chains are actually placed.

The features do use residue identity, through volume, hydropathy, proline and
glycine. That is legitimate here because the sequence is an **input** to the
stability task, not the thing being predicted. It would not be legitimate in
sequence design, where the sequence is the answer. The accompanying physics note
shows what goes wrong when a native-referenced term leaks into a design
benchmark, and it is a large effect, so the distinction is worth stating plainly.

Thirteen base features per position: hydrophobic contact, electrostatic contact,
aromatic stacking, in-register hydrogen-bond ladder, weighted burial, side-chain
entropy on burial, buried-polar penalty, exposed-apolar penalty, volume on
burial, proline, glycine, hydropathy, and explicit backbone hydrogen bonds
(amide N to carbonyl O within 3.5 Å).

Those are expanded with all pairwise products to 104 terms and fitted by ridge
regression, λ = 50. The interactions matter: the same thirteen features fitted
linearly reach 0.733, the expansion takes it to 0.760. Results are insensitive to
λ between 1 and 400.

### What the fit says physically

Coefficients are interpretable only without the pairwise expansion, so all
thirteen base features were refitted linearly with features and target z-scored,
on all 62 structures pooled (4,710 residues, ridge, λ = 50). FoldX scores
stability negatively, so a negative coefficient marks a stabilising feature.

| Stabilising | | Destabilising | |
|---|---|---|---|
| **side-chain volume** | **−0.325** | **buried polar** | **+0.229** |
| proline | −0.233 | weighted burial | +0.192 |
| hydropathy | −0.208 | glycine | +0.082 |
| hydrophobic contact | −0.193 | exposed apolar | −0.006 |
| aromatic stacking | −0.164 | | |
| H-bond ladder | −0.149 | | |
| electrostatics | −0.121 | | |
| side-chain entropy | −0.103 | | |
| backbone H-bonds | −0.096 | | |

**Side-chain volume outranks hydrophobicity**, appearing first while raw
hydropathy is third and hydrophobic contact fourth. That is consistent with tight
steric packing, rather than hydrophobic burial, being the dominant stabilising
interaction in cross-β cores.

Three warnings about reading this table.

**These are coefficients against FoldX, not against experiment.** A large weight
establishes that the feature is needed to reproduce FoldX, not that it captures a
real physical effect.

**The buried-polar coefficient was tested directly and did not survive.** A
pre-registered test against deep mutational scanning of nucleation in two systems
came out contradictory: amyloid-β gave +0.730 with a CI spanning zero, IAPP gave
−0.915 with a CI excluding zero, so the two disagree and IAPP runs the wrong way.
Burial and substitution polarity also turn out to be collinear by construction, so
the test could not separate them. **Treat +0.229 as a property of this fit, not as
an established property of fibrils.**

**Two weights are noise.** Side-chain entropy takes a real coefficient but
removing it changes cross-validated performance by −0.0001, making the model
fractionally better without it, because chi-angle count and side-chain volume
correlate at r = 0.69. The exposed-apolar penalty is indistinguishable from zero.

The full pre-registered test and its failure are written up in the accompanying
physics note.

---

## Reproducing the numbers

Every figure in this README comes from a script in this repository. None of them
need FoldX or a licence; they need numpy and the structures.

```
python verify_amyfold.py        # the 0.752 / 0.760 / 0.770 validation figures
python identity_baseline.py     # the residue-identity baseline
python per_structure_scores.py  # the per-structure table behind all of them
python verify_coefficients.py   # the standardised coefficient table
python baselines_62.py          # the three baseline rows, all on 62 structures
python leak_bound.py            # the reference-state leak bound
python experimental_positions.py  # the transfer test against DMS, no FoldX needed
python fit_vs_transfer.py       # does fitting harder to FoldX cost transfer?
```

The scripts look for Amyloid Explorer `*-residue.pdb` files next to themselves,
in `./structures`, or in whatever directory `AMYFOLD_STRUCTURES` points at:

```
AMYFOLD_STRUCTURES=~/amyloid_explorer python verify_amyfold.py
```

Those structures are the Switch Lab's and are not redistributed here. Get them
from Amyloid Explorer, cited below. `6CU7.pdb` is included so the quickstart
above runs out of the box. `leak_bound_manifest.txt` lists every structure used
for the leak bound, file by file, so that figure can be reproduced exactly.

---

## Data and credit

FoldX reference values and standardised structures from **Amyloid Explorer**
(Switch Lab, VIB/KU Leuven and UT Southwestern):

- Louros N, van der Kant R, Schymkowitz J, Rousseau F (2022) *StAmP-DB: A platform for structures of polymorphic amyloid fibril cores.* Bioinformatics. doi:10.1093/bioinformatics/btac126
- Van der Kant R, Louros N, Schymkowitz J, Rousseau F (2022) *Thermodynamic analysis of amyloid fibril structures reveals a common framework for stability in amyloid polymorphs.* Structure.
- Kyriazis et al. (2025) *Amyloid Explorer: a global atlas of amyloid fibril structures and thermodynamic principles.* bioRxiv 2025.10.15.682595

Structures from the **Amyloid Atlas** (Sawaya, UCLA) and the RCSB PDB.
FoldX: Schymkowitz et al., the FoldX force field.

If you use this, please cite the Switch Lab papers above, since the reference
energetics are theirs.

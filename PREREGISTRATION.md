# Analysis plan and preregistration: hybrid quantum graph networks with explicit edge geometry (TrackML) and a replication on ColliderML

- **Author:** Murat Karanacakoglu, Ankara University
- **Version:** 1.1, 26 December 2026 (changes since 1.0 are listed in section 4)
- **Part A:** Stage 10-3d on TrackML. An exploratory analysis plan, documented during training.
- **Part B:** Replication on ColliderML. A preregistration, written before the data were downloaded, with a test set that is opened once.
- **Source:** English version of sections 10.18, 10.18a and 10.20–10.22 of the Turkish decision record (`TrackML_Asama8_Denetim_Yaniti_ve_Karar_Kaydi.md`). The Part A design is unchanged. If the text and the code disagree for Part A, the analysis code identified in section A8 decides.

## 1. What was known when this was written

Part A was designed and coded before its first run, but this document was written during training. The two dates are kept apart below so that readers can judge them.

| Item | Status |
|---|---|
| Part A design and analysis code | Fixed on 25 December 2026. The distributed notebook predates the first recorded completed run |
| Part A training | 96 of 160 new runs complete (seeds 200–205); the last was saved on 25 December 2026 at 21:50 (UTC+3). One further run has a partial checkpoint, last updated at 22:07. Training is paused and will resume with the same code |
| Inspected so far | Run status, run time, stopping epochs and the software checks in section A7. **Stopping epochs are derived from validation AUC**, so they carry indirect information about it |
| Not inspected | Numerical validation metrics, test metrics and model comparisons from the new runs. The software reads stored validation histories to resume and check runs; no person has inspected them |
| Test evaluation for Part A | No test score file or result table exists in the project output folder |
| Part B | First rules drafted on the evening of 25 December 2026, when 62 Part A runs were complete; sampling, graph and failure rules added in version 1.1. Only the public documentation of ColliderML has been read. The data have not been downloaded, no graph has been built and no model trained |

**Earlier results that were known and informed the design**

- *Coordinates only, same seeds (Stage 10-3b).* The QEN reference arm of Part A is already known. With patience 20, QEN minus its frozen-circuit control was +0.0005 test AUC (95% interval −0.0005 to +0.0015). QEN minus its parameter-matched classical control was +0.0002 (−0.0010 to +0.0013).
- *Explicit geometry in a classical interaction network (Stage 10-3a).* Test AUC rose from 0.921 to 0.9997. The hybrid models in Part A may therefore also approach the ceiling.
- *Early stopping (Stage 10-3b).* In a condition without truth filtering, a QEN advantage of +0.108 AUC over its classical control at patience 5 fell to +0.009 (−0.004 to +0.031) at patience 20. This is why patience 20 is primary here.
- *Locked TrackML test set (400 events, opened once on 18 December 2026).* QNoN was behind its wide classical control by 0.0062 AUC and behind its no-circuit control by 0.0060 AUC. These 400 events are **not** used again in either part.

## 2. Models

All models share a segment-classification graph network with 6 hidden features and three message-passing steps. The edge network produces both the message weights and the final edge score.

**QEN** places a 6-qubit circuit in the edge network. A linear layer maps the edge input to six numbers, which are encoded as RY(π·tanh(·)). Four trainable layers follow, each with RY and RZ on every qubit and a CNOT ring. The edge logit is a·⟨Z₀⟩ + b.

**QNoN** places a 6-qubit circuit with one trainable layer in the node network and returns all six ⟨Z⟩ values. Its edge network is classical.

| Control | Replaces the circuit with | Question it addresses |
|---|---|---|
| C1 (QEN) | Classical network with a similar number of parameters | Does a classical block of similar size do as well? |
| C1g (QNoN) | Classical network with six hidden units and no bottleneck | Does a wider classical block do as well? |
| C2e (both) | The same circuit with its angles frozen at their random start | Does training the circuit angles help? |
| C3 (both) | No block; the tanh of the linear layer is used directly | Is the extra block needed at all? |

For QEN, C3 reads only one of the six coordinates, so it is a weak control. For QNoN, C3 keeps all six.

**Training settings.** They were selected in earlier stages using coordinates only and are not retuned.

| Model | Learning rate | Weight decay |
|---|---:|---:|
| QEN, QEN-C2e | 0.0070502614683641 | 3.9979476683998736e-05 |
| QEN-C1 | 0.0128477880359912 | 1.0255432976732005e-07 |
| QEN-C3 | 0.0159764064016916 | 1.4650244778091626e-05 |
| QNoN, QNoN-C2e | 0.0159764064016916 | 1.4650244778091626e-05 |
| QNoN-C1g | 0.0086383768762019 | 5.042228030788942e-07 |
| QNoN-C3 | 0.0056369557984498 | 1.199904977939351e-06 |

**Training procedure (both parts).** Adam; binary cross-entropy on logits; four events per batch; at most 120 epochs. Training stops after 20 epochs without a validation AUC improvement above 1e-5, and the weights from the best validation epoch are used. A patience-5 result is taken from the same training curve and is secondary.

---

# Part A. Stage 10-3d on TrackML

## A1. Question

When explicit edge geometry is available, does a circuit in the edge network (QEN) or in the node network (QNoN) perform differently from its classical and frozen-circuit controls?

## A2. Data

- TrackML pixel barrel (volume 8), noise hits removed, truth particles with pT > 1 GeV.
- Candidate edges connect adjacent layers, with |Δφ| < 0.3, |Δφ/Δr| < 6e-4 rad/mm and |z₀| < 30 mm. An edge is positive when both hits belong to the same particle.
- 200 training, 50 validation and 200 test events, split by event.
- **These 200 test events were used in earlier exploratory stages. Part A is therefore exploratory, whatever its outcome.**

## A3. Inputs

- *Coordinates:* r/1000, φ/π, z/1000 for each hit.
- *Geometry:* coordinates plus four edge features: Δη, z₀, Δφ/Δr and Δz/Δr. Absolute values are used, standardised with the mean and standard deviation of the training events only.

The four features enter the first linear layer of the edge network through 24 new weights that start at zero. In QNoN the geometry reaches the node circuit only through the messages. In QEN-C3 only 4 of the 24 weights can affect the output; in all other models all 24 can.

## A4. Runs

Seeds 200–209 for every arm, 160 new runs in total.

| Family | Models | Inputs | New runs |
|---|---|---|---:|
| QEN | QEN, C1, C2e, C3 | Geometry (the coordinates arm is read from Stage 10-3b) | 40 |
| QNoN | QNoN, C1g, C2e, C3 | Geometry and coordinates | 80 |
| QNoN, shared settings (secondary) | C1g and C3 trained with QNoN's learning rate and weight decay | Geometry and coordinates | 40 |

## A5. Primary analysis

**Outcome.** Test edge purity at a threshold that targets 99% edge efficiency on the validation events. **Condition:** geometry input, patience 20.

**Threshold.** It is set separately for each model, input, seed and patience setting, as the 0.01 quantile (NumPy, linear interpolation) of the sigmoid scores of all positive validation edges. Edges with a score greater than or equal to the threshold are accepted. Because of interpolation and ties, the validation efficiency is not always exactly 99%, and the realised test efficiency can differ further.

**Unit of measurement.** Test-edge counts are pooled over events within each seed. Purity is TP/(TP + FP) and efficiency is TP/(TP + FN). Paired differences are then averaged over seeds. This is not the mean of per-event purities.

| Family | Comparisons |
|---|---|
| QEN | QEN − C1, QEN − C2e, QEN − C3 |
| QNoN | QNoN − C1g, QNoN − C2e, QNoN − C3 |

C1, C1g and C3 use their own settings from section 2. C2e shares the hybrid model's settings and starting angles, so it is the most direct test of training the circuit angles.

**Uncertainty.** Intervals are percentile intervals from 50,000 bootstrap draws that resample both events and seeds. All models share the same draws. Thresholds stay fixed, so the intervals do not include uncertainty from choosing them. Each family is corrected separately for three comparisons (Bonferroni, 98.33%). No joint claim is made across the two families.

**Decision rule.** The analysis code assigns one label to each primary comparison, checking in this order:

1. The corrected interval includes zero: **not distinguishable**.
2. The interval excludes zero, but the ten leave-one-seed-out means do not all have the same strictly positive or strictly negative sign: **depends on a single seed**.
3. The paired difference in realised test efficiency has the opposite sign to the purity difference, and its unadjusted 95% interval excludes zero: **possible operating-point shift**.
4. Otherwise: **difference supported (exploratory)**.

## A6. Secondary analyses

- Test AUC, realised test efficiency, patience 5, false positive and false negative edges per event, and learning curves.
- The effect of geometry on each model, and the change in each model difference between the two inputs.
- QNoN against C1g and C3 trained with QNoN's settings.
- **New-seed check of two locked results.** QNoN − C1g and QNoN − C3 with coordinates only and their original settings. The locked comparison used 400 different events, patience 5 and at most 40 epochs. Here the test events are the 200 exploratory ones and the limit is 120 epochs, so a change cannot be attributed to the seeds alone.
- **Closed form of the QNoN circuit.** With one layer, the ideal circuit output is a product of cosines. With cᵢ = cos(xᵢ + θᵢ), where xᵢ is the encoded angle and θᵢ the trained RY angle, z₀ = c₁c₂c₃c₄c₅ and zᵢ = c₀c₁…cᵢ for i ≥ 1. For the 40 patience-20 models (QNoN and C2e, both inputs, ten seeds), the original validation logits are compared with (i) the logits from this formula and (ii) the circuit logits with all RZ angles set to zero. The check passes if both largest absolute differences are below 1e-9 in double precision. It covers forward predictions only. A failure is reported; it does not stop the notebook.

Secondary intervals are 95% and uncorrected.

**Exploratory expectation, formed after seeing stopping epochs (seeds 201–203).** With coordinates only, the patience-5 branch ended at epochs 21, 53 and 24 for QNoN, at 70, 65 and 59 for C1g, and at 82, 118 and 120 for C3 (120 is also the training limit). We expect QNoN's AUC deficit against C1g and C3 to be smaller at patience 20 than at patience 5. We make no prediction about whether it closes.

To test this, for each of the two controls we report D₅ and D₂₀, the QNoN − control difference in test AUC at each patience setting, and Δ = D₂₀ − D₅ with a paired 95% interval from the same bootstrap draws. A positive Δ means that QNoN gained relative to the control; "the deficit narrowed" is used only if D₅ is negative. Δ is not an output of the A8 code. It was added in version 1.1 and will be computed by a separate script from the stored scores.

## A7. Checks that stop the analysis

- The 40 stored Stage 10-3b runs must match their recorded hashes, data and settings. **Passed.**
- At initialisation, every geometry model must give exactly the same logits on the first training graph as its coordinates-only version (100 of 100 model and seed pairs). **Passed.**
- With the geometry columns set to zero, full training must reproduce the coordinates-only run for QEN-C3, QNoN-C1g and QNoN (seed 200): same validation AUC history and same patience-20 selected weights, bit for bit. **Passed.** Intermediate tensors at each step are not compared.
- For the 40 QEN reference runs and both patience settings (80 rows), test AUC, purity, efficiency and threshold recomputed from the stored scores must match the Stage 10-3b table within 1e-9. *Runs with the test evaluation.*

If the software or GPU environment differs from Stage 10-3b, geometry minus coordinates for QEN also includes that change. This does not affect the primary comparisons, which are made within the geometry input. At the start of training the environments were identical.

## A8. Code

| Item | SHA-256 |
|---|---|
| Notebook as distributed, without outputs (`trackml_asama10_3d_geometri.ipynb`) | `647ff4bc8f1507bfb4ab62e8d3f4e8b79d9d1534894da72204c75f8180311f4e` |
| Training code | `4ea912614f9679c07a84b12fb713fc43fb4600ed0e255b61d7b92322d869a3d0` |
| Analysis code | `1befac558bff0ec1e2a3f4c4bf711ef0074d78ed0b993c1f53297ec15af0537f` |
| Notebook generator (`make_nb10_3d.py`) | `cceb420a8b4b53eefb0063a9693387f4d7436e897fe66c016fb139392e9e71ee` |
| Shared cells (`ortak10_3.py`) | `6d4b4de67ccf1124fa9defd8f89656ba3c039c87fd888bd4f4aaf3ef7fd292dc` |

Saving the notebook in Colab changes the file hash. The training and analysis code hashes are constants written into the notebook by its generator, and the cell under "1. Ortam" prints their first ten characters. They identify the version; on their own they do not prove that a copy was not edited by hand. The flag `SADECE_PILOT` ("pilot only") was changed from `True` to `False` after the pilot. It controls only which runs are executed.

---

# Part B. Replication on ColliderML

## B1. Purpose

Part B repeats four Part A comparisons on a separate detector simulation with a different hit selection. Every model is trained from scratch and the test set is opened once. **All six models are trained whatever Part A shows.** Part A results will not be used to choose models, outcomes, comparisons or directions.

## B2. Data and event selection

**Source.** The zero-pile-up sample `ttbar_pu0` of [CERN/ColliderML-Release-1](https://huggingface.co/datasets/CERN/ColliderML-Release-1), configurations `ttbar_pu0_particles` and `ttbar_pu0_tracker_hits`, both from the published `train` split. Revision `64c3d2f112df3d5d20979d22da7cfdff13e10c4b`. We define our own event partitions. Tables are joined on `event_id`, with `particles` as the left table, and particle identifiers are resolved within each event.

**Event pool.** Files in each configuration are sorted by name. The pool is the set of `event_id` values found in both the first `particles` file and the first `tracker_hits` file. If it holds fewer than 670 events, the next file of each configuration is added until it does. Only the `event_id` columns are read at this step. An `event_id` that appears twice in one table stops the procedure.

**Selection.** For each event in the pool, the UTF-8 string `CERN/ColliderML-Release-1|64c3d2f112df3d5d20979d22da7cfdff13e10c4b|ttbar_pu0|<event_id>` is hashed with SHA-256, with the identifier written as a decimal integer without leading zeros. Events are sorted by the hash bytes in ascending order; ties are broken by the numerical identifier.

| Positions (zero-based) | Set | Events |
|---|---|---:|
| 0–19 | Development | 20 |
| 20–219 | Training | 200 |
| 220–269 | Validation | 50 |
| 270–669 | Test | 400 |

The four lists and their hashes are published before training. No event is replaced afterwards.

**Access.** Only development events are examined while the graph is defined. A file may physically contain test events, but their hit and particle columns are not analysed before the test set is opened.

## B3. Models and runs

QEN, QEN-C1, QEN-C2e, QNoN, QNoN-C1g and QNoN-C2e, with geometry input and the settings and training procedure in section 2. Each control keeps its own settings. Seeds 500–509, 60 runs. Part B is limited to these four shared comparisons; the two C3 comparisons stay in Part A only.

## B4. Primary analysis

- **Outcome:** test purity, with the threshold, pooling and seed averaging defined in section A5, at patience 20.
- **One family of four comparisons:** QEN − C1, QEN − C2e, QNoN − C1g, QNoN − C2e.
- **Intervals:** same bootstrap method as Part A (50,000 draws; generator seed 0 for events and 1 for seeds), Bonferroni-corrected for four comparisons (98.75%).
- **Decision rule:** the same four steps as in section A5, without the word "exploratory" in the last label.

**Replication wording, fixed in advance for each comparison**

| Part A | Part B | Reported as |
|---|---|---|
| Supported | Supported, same direction | Replicated |
| Supported | Supported, opposite direction | Opposite direction; not replicated |
| Supported | Any other label | Not replicated (this does not show equivalence) |
| Not supported | Supported | Seen only in ColliderML; new finding |
| Not supported | Not supported | No difference shown in either dataset (this does not show equivalence) |

"Supported" means label 4 of the decision rule. Every other label counts as not supported.

**Ceiling note.** If both models in a comparison have mean test purity of at least 0.995 (99.5%), the label is still reported, with the note "near ceiling, limited headroom for improvement". This is a description, not a measure of statistical power.

**Secondary outcomes:** test AUC, realised efficiency and patience 5. Track-level results will be labelled exploratory unless their algorithm and metrics are published before the test set is opened.

## B5. Graph definition

**Fixed now**

- *Layers:* the four innermost pixel barrel layers, ordered by the median measured radius of their hits. The documentation suggests `volume_id = 17` and `detector = 1` for the pixel barrel; both are checked on the development events.
- *Hits:* measured `x`, `y`, `z` only. No truth-based hit selection is applied, unlike in Part A.
- *Candidate edges:* pairs of hits on adjacent layers with |Δφ| < 0.3. The other two cuts are chosen from a fixed grid: |Δφ/Δr| below 6e-4, 9e-4 or 1.2e-3 rad/mm, and |z₀| below 30, 60, 100, 150 or 200 mm.
- *Coverage:* among all pairs of hits on adjacent selected layers that share a valid particle with pT > 1 GeV, the fraction kept as candidate edges, pooled over the 20 development events.
- *Choice of cuts:* the grid pair with the fewest candidate edges among those with coverage of at least 0.95. Ties are resolved by the tighter |Δφ/Δr| cut.
- *Labels:* an edge is positive only if both hits carry the same valid particle identifier, at any pT. An identifier is valid only if it matches a particle listed for that event. Two hits with missing or unmatched identifiers never form a positive edge. The TrackML convention that identifier 0 means "no particle" is not assumed.
- *Inputs:* the coordinates and four geometry features of section A3, computed from measured positions. Geometry scaling uses the training events only. True positions, particle identifiers and pT are never inputs.

**Decided on the 20 development events and published before training:** the layer identifiers and radii, the selected pair of cuts, the coverage, and how missing particle identifiers are marked. The positive-edge fraction is reported and has no pass mark.

**If this fails.** If the pinned revision or its files cannot be retrieved, if no grid pair reaches 0.95 coverage, if the four layers cannot be identified, or if the graphs do not fit the available GPU memory with four events per batch, training does not start. A new version of this document is published first.

## B6. Failures and missing data

- *Interrupted training* resumes from its last checkpoint. A run that stops with a non-finite loss is repeated once from the start with the same seed. If it fails again, it is recorded as failed.
- *Collapsed models* (constant scores) are not failures. They are kept in every average and counted separately.
- *No accepted edges:* purity is set to 0 and reported.
- *Missing runs:* a primary comparison needs all ten seed pairs. If a pair is missing, the available pairs are reported as "incomplete", and the comparison cannot be labelled supported.

## B7. Opening the test set

Before opening, one manifest is published with the hashes of the event lists, weights, thresholds, analysis code and software environment, and the bootstrap seeds. The analysis code for Part B has not been written yet; it must implement the rules in this document.

The 400 test events are then scored once. Scores are saved model by model, and no metric is computed or displayed until all score files exist. If the session is interrupted, scoring continues with the models that have no score file; saved scores are not recomputed. Any analysis added afterwards is labelled exploratory.

---

# 3. Limits on interpretation

- An interval that includes zero is not evidence that two models are equivalent.
- QEN and QNoN are not compared with each other. They differ in circuit depth and training settings.
- An advantage over C3 alone is not evidence of a quantum contribution.
- All circuits are simulated without noise. Nothing here tests quantum hardware or computational speed-up.
- Edge purity is not track-finding efficiency.
- Results apply to training with at most 120 epochs. Many runs reach that limit.

# 4. Changes

Any change after publication will be added below with its date, its reason and what had been seen at that time. Earlier versions stay available in the repository history.

| Version | Date | Change | Seen at that time | Effect on primary analyses |
|---|---|---|---|---|
| 1.0 | 26 December 2026 | First English version | As in section 1 | — |
| 1.1 | 26 December 2026 | After an external check of version 1.0. Part A: described as an exploratory plan documented during training; stopping epochs disclosed as indirect validation information; threshold, pooling and decision steps written exactly as coded; scope of the software checks corrected; the cell that prints the code hashes corrected; Δ added as a secondary analysis | As in section 1; no new run and no score | Part A: none. The code is unchanged |
| 1.1 | 26 December 2026 | Part B: dataset revision, event pool, selection algorithm, graph rules, minimum coverage and failure rules added; ceiling note reworded; track-level results made exploratory by default | As in section 1; ColliderML data not downloaded | Part B: rules that version 1.0 left open are now fixed. Models, outcome, comparisons and intervals are unchanged |

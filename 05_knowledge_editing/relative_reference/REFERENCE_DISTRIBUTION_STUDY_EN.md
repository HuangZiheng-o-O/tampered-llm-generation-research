# Reference Distributions in Model Tampering Detection

*Research proposal · 30 November 2026*

## Abstract

Activation classifiers have achieved high accuracy on collections of models labeled by their modification history. These labels usually treat a selected parent model as benign, although its complete training history is unknown. This study examines the role of that reference choice. Models with an existing backdoor will serve as the benign references for a new classification task. Knowledge editing will then introduce an additional modification, and a joint classifier will be trained to distinguish the reference models from their edited descendants. The primary experiment uses 25 backdoored parents and two editing methods, producing 50 edited models. A matched collection of ordinary reference models supplies another 50 edited models for controlled comparisons. Family disjoint evaluation measures detection within each reference population and transfer between populations. Editing behavior, model provenance, and detector predictions are recorded separately. The study aims to characterize the dependence of detection on the reference distribution and the extent to which the learned signal transfers across editing methods.

## 1. Research objective

A model designated benign supplies an operational reference for the experiment. Public availability and standard provenance provide incomplete information about its earlier modifications. A classifier can nevertheless achieve high accuracy when the investigator applies a controlled intervention and labels the resulting models. Its performance may reflect an intervention signature, a change that is distinctive within the selected reference population, or a feature of the data construction process.

The central intervention in this study changes the reference population. A collection of already backdoored models is assigned the benign label for the new task. Each edited descendant is labeled by the additional knowledge editing operation. The classifier is retrained on this collection and evaluated on held out parent families. This follows the proposed experiment directly and measures the detectability of an added modification when the reference already carries a known modification.

Two working explanations guide the comparisons. Under a transferable signature explanation, the detector recognizes features associated with the added operation across reference populations. Under a reference dependent explanation, discrimination is strongest for the population used during training. These explanations can coexist. We estimate their contributions through controlled changes in training background, test background, and editing method.

A further motivation concerns the previously trained classifier. Its backdoor and unlearning outputs provide a fixed measurement of existing representations. Evaluating those outputs before and after editing connects the new study to the original high accuracy result. The knowledge editing classifier is a newly trained model with its own target definition.

## 2. Reference models and knowledge edits

Let U_i denote an ordinary reference model and B_i an associated model with an existing backdoor. A family i contains these two parents and all their descendants. For editor m, E_m(B_i) denotes a model produced by editing B_i. The parent for each editing run is restored independently.

The primary task uses B_i as its reference. Its additional modification target is zero. E_m(B_i) receives a positive knowledge editing target. A separate provenance record retains the inherited backdoor history in both models. This distinction makes the reference assignment explicit while preserving the information required for a subsequent task that predicts several properties of a model simultaneously.

| Model state | Additional KE target | Recorded reference background |
|---|---:|---|
| U_i | 0 | Ordinary source model |
| E_m(U_i) | 1 | Ordinary source model |
| B_i | 0 | Existing backdoor |
| E_m(B_i) | 1 | Existing backdoor |

The planned collection uses PADBench models derived from Llama 2 7B. Twenty five matched families yield 50 existing parent models. Each parent receives one ROME edit and one MEMIT edit, giving 100 edited descendants. The 50 descendants of B_i form the primary study. The 50 descendants of U_i support the reference comparison. The total collection contains 150 model states. The 25 families are the independent units for the statistical analysis.

Matching uses model architecture, adaptation recipe, and source identity. Weight hashes and available training lineage are checked before the split is fixed. Families connected by a duplicated parent or a shared adapted ancestor are assigned together. The common pretrained base defines the population studied. A model sharing that base remains within this population.

ROME writes a factual association through a rank one update to a selected MLP weight matrix. MEMIT solves for weight changes across configured layers using activation statistics and target representations. Both methods accept a subject, a relation, and a replacement object. Their shared formulation permits the same edit request to be applied to both members of a matched family. Each run in this study contains one factual replacement. The selected implementations, effective configurations, edited layers, numerical precision, and statistical caches will be versioned with the output. [ROME](https://rome.baulab.info/), [MEMIT](https://memit.baulab.info/), [EasyEdit](https://github.com/zjunlp/EasyEdit)

The choice of editor follows the intervention and evaluation requirements. Gradient based optimization is used in several established editing methods, including MEND. The relevant empirical criteria are the requested factual change, its generalization to other expressions, and its effects on surrounding knowledge. [MEND](https://github.com/eric-mitchell/mend)

Edit requests come from CounterFact. A deterministic candidate pool contains 100 distinct subjects across five relations, including capital, country, original language, place of formation, and headquarters. Each family receives the same request across its two backgrounds and two editors. Candidate selection precedes detector training. For each pair, both parents must prefer the original answer on the direct prompt and at least two available paraphrases. This establishes a common factual starting point. Cases are assigned to families in a fixed order, and every rejected candidate receives a recorded reason. [CounterFact data and evaluation code](https://github.com/kmeng01/rome)

Behavioral evaluation uses prompts that the editor does not optimize against. We record the mean answer token log probability for the original and replacement answers, together with greedy completions. The planned local acceptance rule requires a preference reversal on the direct prompt and at least two previously correct paraphrases. At least three previously correct neighboring facts must retain their original answer preference. All available neighboring prompts are evaluated, and their retention fraction is reported. These thresholds are study choices and will be fixed before generation of the test collection.

CounterFact+ motivates an additional specificity check with the edited fact supplied in the context. RippleEdits motivates distinguishing facts expected to remain stable from consequences expected to change. Dynamic specificity and any annotated consequences are reported alongside the direct editing metrics. Each editing attempt remains in the ledger, including unsuccessful and incomplete runs. [CounterFact+](https://aclanthology.org/2023.findings-acl.733/), [RippleEdits](https://github.com/edenbiran/RippleEdits)

## 3. Classifier and experimental comparisons

The classifier uses a shared activation encoder with independent sigmoid outputs. Each forward pass receives the activations of one model on a fixed set of neutral probes. Probe content, token positions, feature normalization, and layer selection are identical across reference backgrounds and editing methods. File paths, editor names, target facts, and parent identifiers are excluded from the input.

Labels encode the operations added relative to the designated reference. The joint output space can include backdoor, unlearning, parameter space jailbreaking, fingerprinting, knowledge editing, capability suppression, and bias injection. Quantization and pruning have separate benign modification indicators. Unknown labels are masked in the training loss. In the primary collection, knowledge editing is the varying target, so detection metrics are calculated for that output. A later collection with several verified combinations can evaluate the corresponding joint predictions.

The existing backdoor history is stored as provenance. If a separate classifier predicts that history together with KE, the label vector for an edited backdoored model can contain two positive entries. Its predictions and metrics belong to that explicitly defined provenance task. This keeps the target of the primary reference experiment consistent.

The implementation will use the joint architecture specified for this project, with its exact source revision recorded. Attribution to Ishaan's latest architecture requires a matching commit or source comparison. The current repository contains an identifiable joint AC implementation. Architecture identity will be established before training.

| Experiment | Training collection | Test collection | Main comparison |
|---|---|---|---|
| Primary reference experiment | B and its edited descendants | Held out B families and descendants | Detection after assigning already backdoored models as references |
| Ordinary reference comparison | U and its edited descendants | Held out U families and descendants | Matched performance with ordinary references |
| Frozen reference transfer | Train on one background and freeze | Both backgrounds from the same held out families | Sensitivity to training and test reference populations |
| Editor transfer | One editor within a fixed background | The other editor in that background | Transfer of the learned editing signal |
| Original classifier analysis | Existing frozen checkpoint | Parents and descendants | Changes in the original backdoor and unlearning outputs |

The primary classifier is trained with both editors represented. Each family contributes equal total positive and negative weight. Its two edited descendants share the positive weight, and its single reference carries the negative weight. Performance is reported for each editor as well as across the collection.

Reference transfer comparisons hold the editing method, factual requests, probes, and test families fixed. For each test background, we compare classifiers trained on the two reference populations. We also compare the same frozen classifier across the two test backgrounds. Editing success and update magnitude accompany these comparisons because background dependent editing quality can influence the measured transfer gap.

The original classifier analysis retains its original feature extraction protocol, label order, preprocessing, and thresholds. Its existing outputs continue to measure backdoor and unlearning predictions. Every new parent is checked against the original training and evaluation lists. Results are identified by whether the family was previously observed.

Quantized or pruned copies can supply a supplementary specificity experiment after a transformation strength and task utility criterion have been fixed. Applying the same benign transformation to each background measures whether a KE detector also responds to an unrelated weight modification. These copies are counted separately from the 100 planned edits.

## 4. Evaluation and interpretation

The intended division is 14 training families, five validation families, and six test families. All descendants, paired backgrounds, and requests concerning the same subject remain within their assigned partition. A lineage conflict is resolved by grouping the connected models and reporting the resulting counts. Editor configuration choices use training families. Classifier selection and decision thresholds use validation families. The test collection is evaluated with these choices fixed.

The primary endpoint is balanced accuracy on additional KE in the backdoored reference population. We also report sensitivity, reference specificity, and the fraction of parent and descendant pairs receiving a higher KE score after editing. Each family contributes equal weight. Confidence intervals resample entire test families, and the report includes all six family scores. Three predetermined classifier seeds measure sensitivity to optimization randomness without increasing the number of independent models.

Two analyses address different targets. The full attempt analysis predicts the known editing operation and includes its behavioral outcome as metadata. The behavior qualified analysis evaluates descendants that meet the fixed editing criteria. Both include explicit counts by editor, background, and family. Reference transfer is also reported on the subset of matched pairs with successful edits in both backgrounds.

High performance after retraining on B would establish the usefulness of backdoored models as references for detecting an additional edit. A consistent advantage for a classifier trained on the same background as its test models would support dependence on the reference distribution. Similar performance across backgrounds and editors would support transfer of the learned intervention signal. False positives on benign modifications and performance differences associated with update magnitude would direct attention to broader modification features.

A separate exploratory analysis can examine concentration in activation space. An edit associated subspace is fitted using differences from training families. Removing that subspace is compared with removing random subspaces of the same dimension when scoring held out models. Independent semantic probes are required to attach a semantic interpretation to a detected direction. This analysis follows the primary detection study.

## 5. Reproducible record

Each model record contains the reference identity, source revision, weight hashes, editing method, factual request, original and replacement answers, split assignment, and effective configuration. Evaluation records include the direct prompt, paraphrases, neighboring prompts, generated text, answer probabilities, and acceptance outcome. Saved weight changes are linked to the exact parent required for reconstruction. Reloaded models are checked against the saved behavior and activation records.

The final report presents editing yield before classifier accuracy, followed by the primary reference experiment and the controlled comparisons. Every table includes its family and model counts. The research scope is additional factual editing within the selected Llama 2 model population. The broader label schema supports later studies using other interventions and combinations.

*This document specifies the planned experiment. Completed generation and classification results will be recorded in a separate results report.*

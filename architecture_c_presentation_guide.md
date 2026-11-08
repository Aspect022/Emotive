# Architecture C: presentation and technical guide

**Purpose:** a detailed, presentation-ready explanation of the best-scoring model in the saved CogProfile-Net benchmark, with an accurate description of what the current code actually computes.

> **Short result:** Architecture C (v5) scored **81.74% mean accuracy (±0.62 percentage points)** across five folds under the historical `tier2` window-level evaluation. This is the top result in the saved C/E benchmark, but the split and preprocessing allow information leakage. Present it as a result under that protocol, not as demonstrated accuracy on unseen students or independent trials.

## 1. Executive summary

Architecture C combines two learned EEG representations:

1. **Electrode-graph branch:** per-electrode handcrafted spectral/time-domain features go through five GATv2 modules. Their pooled embeddings are treated as tokens by a small Transformer that combines the five frequency-band identities.
2. **Covariance branch:** each EEG window is filtered into five bands; regularized covariance matrices are matrix-logged and vectorized, then mapped through an MLP.

A learned two-way soft gate fuses the branch embeddings. The shared representation feeds an Evidential Deep Learning (EDL) classification head, an auxiliary classifier, and a Deep Embedded Clustering (DEC) head. Classification uses the EDL head; the auxiliary and clustering losses act as training regularizers.

The design aims to capture complementary information: relationships among electrodes, interactions among band tokens, and covariance/connectivity structure. The result alone does **not** prove that each component improved performance; ablation experiments are needed for that claim.

## 2. Results at a glance

| Measure | Architecture C result |
|---|---:|
| Mean accuracy | **81.74%** |
| Fold-to-fold standard deviation | **0.62 percentage points** |
| Balanced accuracy | 0.8076 |
| Macro-F1 | 0.8101 |
| Macro precision | 0.8133 |
| Macro recall | 0.8076 |
| Cohen's kappa | 0.7687 |
| Trainable parameters | 529,100 (about 0.53 million) |
| Training/evaluation time | about 1.1 hours for five folds |

Fold accuracies: **81.15%, 81.07%, 81.83%, 81.87%, 82.79%**.

Per-class F1 averaged over the five folds:

| Task class | Mean F1 | What it suggests |
|---|---:|---|
| Arithmetic | 0.864 | Strongest class in this run |
| Attention | 0.854 | Strong and relatively consistent |
| Spatial | 0.815 | Moderate to strong |
| Reading | 0.788 | Some confusion remains |
| Pattern | 0.729 | Weakest class; main opportunity for improvement |

The pooled out-of-fold confusion counts below sum the five test folds. Rows are true labels and columns are predictions. The class order is Arithmetic, Pattern, Reading, Attention, Spatial.

| True \\ Predicted | Arithmetic | Pattern | Reading | Attention | Spatial |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 6,101 | 371 | 322 | 223 | 107 |
| Pattern | 392 | 3,724 | **625** | 338 | 186 |
| Reading | 248 | 430 | 6,575 | 537 | 413 |
| Attention | 137 | 253 | 479 | 8,891 | 471 |
| Spatial | 117 | 167 | 475 | 611 | 5,611 |

The most notable off-diagonal error is **Pattern predicted as Reading** (625 cases). Pattern recall averaged about 0.707 across folds, below the other classes. This points to a concrete error-analysis target, but the cause could be model representation, task labels, or similarity in the underlying EEG; the confusion matrix cannot distinguish those explanations.

### Figures from the run

- [Architecture C pooled confusion matrix](../bench_out_C_E_fixed/architecture_C_confusion_matrix.png)
- [C versus E metric chart](../bench_out_C_E_fixed/architecture_C_E_metric_comparison.png) — the chart explicitly compares different split protocols, so it is descriptive rather than a controlled architecture comparison.
- [Saved fold metrics and per-class reports](../bench_out_C_E_fixed/arch_C_20261006_235202.json)

## 3. Task and data represented by the model

The benchmark predicts one of five task labels: **Arithmetic, Pattern, Reading, Attention, or Spatial**. The input is EEG from 14 Emotiv electrodes:

`AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4`.

Each original four-second trial contains 512 samples per channel at 128 Hz. The loader makes thirteen one-second windows per trial (128 samples each), advancing 32 samples at a time. Neighboring windows therefore overlap by 96 samples, or 75%.

The benchmark reports 2,908 original trials expanded into **37,804 windows**, with data from 25 subjects. These windows are not 37,804 independent trials: windows from a single source trial are highly related because of the overlap.

## 4. Model architecture diagram

This diagram follows the current `ArchC.forward()` implementation. `x_band` is produced by the dataset, but is currently not consumed by the model.

```mermaid
flowchart LR
    EEG["EEG window\n14 electrodes × 128 samples"]
    EEG --> NF["13 handcrafted features\nper electrode"]
    EEG --> ADJ["Absolute Pearson correlation\n14 × 14 adjacency/mask"]
    EEG --> COV["5 band-pass filters\nregularized covariance\nmatrix logarithm"]
    COV --> VEC["Upper triangle per band\n5 × 105 = 525 features"]

    NF --> GAT1["GATv2 module 1\n14 nodes × 64"]
    NF --> GAT2["GATv2 module 2\n14 nodes × 64"]
    NF --> GAT3["GATv2 module 3\n14 nodes × 64"]
    NF --> GAT4["GATv2 module 4\n14 nodes × 64"]
    NF --> GAT5["GATv2 module 5\n14 nodes × 64"]
    ADJ -. "same adjacency mask" .-> GAT1
    ADJ -. "same adjacency mask" .-> GAT2
    ADJ -. "same adjacency mask" .-> GAT3
    ADJ -. "same adjacency mask" .-> GAT4
    ADJ -. "same adjacency mask" .-> GAT5
    GAT1 --> POOL["Mean over 14 electrodes\n5 × 64 pooled features"]
    GAT2 --> POOL
    GAT3 --> POOL
    GAT4 --> POOL
    GAT5 --> POOL
    POOL --> PROJ["Five projections\n64 → 128"]
    PROJ --> ST["Band identity encoding +\nlearned position + CLS token\n2-layer Transformer"]
    ST --> ZA["Graph/spectral embedding\n128-D"]

    VEC --> MLP["Riemannian feature MLP\n525 → 256 → 128"]
    MLP --> ZB["Covariance embedding\n128-D"]
    ZA --> GATE["Learned 2-way softmax gate\nweighted fusion"]
    ZB --> GATE
    GATE --> Z["Fused embedding z\n128-D + projection + LayerNorm"]
    Z --> EDL["EDL evidence head\n5 task probabilities + uncertainty"]
    Z --> AUX["Auxiliary 5-class head"]
    Z --> DEC["DEC soft assignments\n8 learned cluster centers"]

    BAND["Dataset also computes x_band\n5 × 16 × 32"] -. "currently unused" .-> UNUSED["Not connected to ArchC.forward()"]
```

### Tensor dimensions, in order

| Stage | Shape per example | Description |
|---|---:|---|
| Raw EEG window | 14 × 128 | 14 electrodes, 128 samples (1 second) |
| Node features | 14 × 13 | 13 handcrafted values for each electrode |
| Adjacency | 14 × 14 | Absolute Pearson correlations; diagonal set to zero |
| One GATv2 output | 14 × 64 | Four attention heads combined into 64 channels |
| Five pooled/projected band tokens | 5 × 128 | Mean across electrodes, then learned projection |
| Spectral Transformer output | 128 | CLS representation for the set of five tokens |
| Riemannian feature input | 525 | Five symmetric matrices, 105 upper-triangle values each |
| Riemannian MLP output | 128 | Covariance-branch embedding |
| Fused representation | 128 | Soft-gated blend of two branch embeddings |
| Class output | 5 | Evidential probabilities for the task classes |

## 5. Component-by-component explanation

### 5.1 EEG window and frequency bands

The configured bands are:

| Band | Frequency range |
|---|---:|
| Delta | 0.5–4 Hz |
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–30 Hz |
| Gamma | 30–45 Hz |

These ranges provide a convenient way to summarize EEG power and covariance across broad frequency regions. They are engineering feature bands; the model does not establish that any one band is a direct measurement of a psychological state.

### 5.2 Electrode node features

Each of the 14 electrodes is represented by 13 calculated features:

1. Five Welch power spectral density averages, one per configured band.
2. One engagement-style ratio: beta power divided by alpha plus theta power.
3. Four wavelet coefficient energy values using a Daubechies-4 wavelet decomposition.
4. Three Hjorth-style signal descriptors derived from variance and successive differences.

The purpose is to give the graph layer compact frequency and signal-shape summaries at every electrode. This is a hand-designed feature representation, not raw voltage.

### 5.3 Electrode graph and GATv2 modules

The graph nodes are electrodes. An edge is admitted to the attention mask when the pairwise absolute Pearson correlation is greater than zero; the diagonal is excluded. GATv2 computes learned attention between nodes and aggregates information across electrodes. The configured layer uses 4 heads, 64 total output dimensions, dropout, and batch normalization.

**Implementation detail to explain accurately:** the code creates five GATv2 modules, one for each intended band token, but it sends the same 14 × 13 node features and same adjacency to all five. The modules have separate weights, so they can learn different projections, but their input node features are not separately filtered for delta, theta, alpha, beta, and gamma. The band identity enters later through the Transformer’s fixed frequency descriptors. Consequently, “five band tokens” describes the model’s organization, not five independently band-filtered graph inputs.

The graph routine uses `adj > 0` as a mask; it does not add the correlation magnitude as an attention bias. Since Pearson values are commonly nonzero, this may produce a nearly dense graph. The adjacency should therefore be described as an edge mask based on correlation, not as a weighted physiological connectivity estimate.

### 5.4 Electrode pooling and spectral Transformer

After graph attention, the model averages the node representations over the 14 electrodes, giving one 64-dimensional vector per GAT module. A learned linear map projects each vector to 128 dimensions.

The spectral Transformer then processes five tokens plus a learned CLS token. Each band token receives a learned encoding generated from three known descriptors—low frequency, high frequency, and bandwidth—plus a learned positional embedding. The Transformer has 2 encoder layers, 4 attention heads, 128-dimensional hidden states, and a 256-dimensional feed-forward layer. Its CLS output is the 128-dimensional graph/spectral representation.

**Why this design was chosen:** attention can learn relationships among the band-labelled tokens, while the graph modules model electrode interactions. The CLS token lets the Transformer produce one fixed-size summary for the entire EEG window.

### 5.5 Riemannian covariance branch

For each one-second EEG window, the feature builder:

1. Applies a fourth-order Butterworth band-pass filter for each of the five bands.
2. Estimates a 14 × 14 covariance matrix using Ledoit–Wolf shrinkage to regularize the estimate.
3. Adds a small diagonal stabilizer, eigendecomposes the matrix, and takes the matrix logarithm.
4. Vectorizes the upper triangle, including the diagonal: 14 × 15 / 2 = 105 values per band.
5. Concatenates the five band vectors into 525 features.

The branch MLP maps **525 → 256 → 128**, with ReLU and 0.4 dropout between its linear layers. Covariance features summarize relationships between channels in a way that is complementary to the learned graph representation.

### 5.6 Fusion

The model concatenates the two 128-dimensional branch outputs and maps them to two softmax weights. Those weights sum to one and blend the graph/spectral vector with the covariance vector. A 128-to-128 projection and LayerNorm produce the fused embedding `z`.

This lets training adjust the relative contribution of the two branches for each example. The saved run does not include a report of the learned gate weights, so do not claim that one branch dominated or was more important without extracting and analyzing those weights.

### 5.7 Classification, uncertainty, and auxiliary heads

- **EDL head (main output):** maps the fused representation through a 128 → 64 → 5 network. Softplus outputs nonnegative evidence. Adding one produces Dirichlet concentration parameters (`alpha`); normalizing them gives class probabilities. The predicted class is the largest probability.
- **Uncertainty indicator:** computed as `K / sum(alpha)`, where `K = 5`. Low total evidence gives higher uncertainty. This is a model-derived signal and should not be described as calibrated confidence without a separate calibration study.
- **Auxiliary classifier:** a direct linear 128 → 5 classifier. Its cross-entropy loss encourages the shared embedding to retain class-discriminative information.
- **DEC head:** computes Student-t soft assignments to 8 learned cluster centers. A clustering loss is introduced later in training as a representation regularizer; the cluster IDs are not the five task predictions.

## 6. Training procedure

The saved C run used the following settings:

| Setting | Value |
|---|---:|
| Folds | 5 |
| Maximum epochs per fold | 60 |
| Batch size | 256 |
| Optimizer | AdamW |
| Initial learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Learning-rate schedule | Cosine annealing to 0.000001 |
| Gradient clipping | Maximum norm 1.0 |
| Dropout in covariance MLP | 0.4 |
| DEC clusters | 8 |
| EDL KL anneal duration | 15 epochs |

The total training objective is:

```text
L = L_EDL + 0.3 × L_auxiliary_CE + 0.05 × L_DEC
```

The DEC term is zero during the first 70% of training. At the start of the following epoch, centroids are initialized with a NumPy k-means++/Lloyd implementation on training-fold embeddings. The EDL loss combines a probability/evidence mean-square term with a KL regularizer whose weight increases over the first 15 epochs.

Validation accuracy is checked each epoch. The best validation-accuracy model state for that fold is restored, then evaluated once on that fold’s test set. This is why the final reported fold accuracy is a held-out test metric; an epoch’s validation accuracy is a separate measure and should not be reported as the final accuracy.

## 7. Evaluation protocol and what the score means

The saved Architecture C result used **`tier2`**, the historical window-stratified split. Windows are stratified independently, rather than grouping all windows from an original trial together. Because each original trial is cut into thirteen windows with 75% overlap, closely related windows can occur in training and test partitions. Participants can also occur across partitions.

There is another leakage issue: the saved C pipeline standardizes the Riemannian features using mean and standard deviation computed from the **full dataset before fold splitting**. The held-out fold therefore influences preprocessing statistics.

These choices make the 81.74% result useful for reproducing the historical benchmark, but they likely make it optimistic as a measure of generalization. In the slide deck, label it clearly, for example:

> “81.74% mean accuracy on five-fold historical window-level evaluation (`tier2`; overlapping windows and full-dataset Riemannian scaling).”

Do not label it “81.74% on unseen students.” For an estimate on new independent trials, keep all windows from each trial in one split and fit normalization on training folds only. For performance on new students, hold out participants as groups as well.

## 8. Why the architecture was designed this way

| Design choice | Intended benefit | What the evidence currently supports |
|---|---|---|
| Electrode graph | Represent spatial relationships among EEG channels | The model runs and performs well under the reported split; contribution needs an ablation |
| GATv2 attention | Learn which electrode messages matter | Learned attention is part of the implementation; physiological interpretability is not established |
| Five band tokens + Transformer | Learn interactions among frequency-labelled summaries | Plausible modeling intent; current graph inputs are not independently filtered by band |
| Log-covariance/Riemannian features | Represent multichannel covariance structure compactly | A complementary 525-value branch is implemented; benefit needs an ablation |
| Soft gate | Adaptively combine graph and covariance embeddings | Gate exists; actual branch weights have not been summarized |
| EDL head | Produce class probabilities with an evidence-derived uncertainty signal | Uncertainty is calculated; calibration has not been demonstrated |
| Auxiliary CE and DEC losses | Encourage discriminative and structured embeddings | These losses are used in training; their individual gains require controlled ablations |

The safest explanation is that the model combines several complementary inductive biases, and the benchmark found the overall combination effective under the historical split. Do not attribute the score to any single branch without controlled experiments.

## 9. Strengths, limitations, and opportunities

### Strengths

- Combines electrode-level features, learned graph aggregation, cross-token attention, and covariance descriptors.
- Compact model at about 0.53 million trainable parameters.
- Uses five-fold evaluation and selects checkpoints by validation performance.
- Reports accuracy plus macro metrics, class reports, kappa, uncertainty, and pooled out-of-fold confusion matrices.
- Pattern errors are visible and can guide a targeted next experiment.

### Limitations to disclose

- Historical window split allows overlapping windows from the same source trial to cross partitions.
- Riemannian standardization used full-dataset statistics in C.
- This is not a participant-held-out generalization score.
- The graph branch’s five modules receive the same node feature tensor; the generated band-image tensor is not used by `ArchC.forward()`.
- The adjacency is used as a positive-edge mask, not as correlation-weighted attention; it may be almost dense.
- No ablation proves that GAT, Transformer, Riemannian features, EDL, auxiliary loss, or DEC individually improves the result.
- EDL uncertainty has not been calibrated against observed error rates.
- Low fold standard deviation describes these folds; it is not a participant-level confidence interval.

### Recommended next experiments

1. **Fair evaluation first:** run C on trial-grouped folds with training-fold-only scaling. Use participant-grouped test folds too if the intended use is on new students.
2. **Make C/E comparable:** run both architectures on identical predefined folds and use the same preprocessing rules, metrics, seeds, and tuning budget.
3. **Ablate branches:** graph/spectral branch only; covariance branch only; both with learned gate. Then test auxiliary CE and DEC separately.
4. **Fix/test band conditioning:** provide genuinely band-specific node features to each graph module or replace the five independent GAT passes over identical inputs with one GAT plus explicit per-band summaries. Compare under identical folds.
5. **Improve graph definition:** assess a sparse, thresholded or top-k correlation graph; preserve signed correlations if justified; compare with the current positive-edge mask.
6. **Target Pattern:** inspect trial-level labels and signals, then try class-weighted cross-entropy or focal loss. Track macro-F1 and Pattern recall as well as accuracy, since accuracy may hide class-specific regressions.
7. **Calibrate uncertainty:** assess reliability diagrams, Brier score, and expected calibration error on held-out grouped data before interpreting EDL uncertainty as confidence.

There is no defensible guarantee that these changes will produce 85%+ on an honest grouped split. The first goal should be a valid and reproducible estimate; performance improvements can then be measured against that baseline.

## 10. Suggested PowerPoint structure

1. **Title and goal** — CogProfile-Net Architecture C; classify five cognitive task types from EEG.
2. **Dataset** — 14 channels, 1-second windows, five labels; show the 14-electrode montage and explain the overlapping-window construction.
3. **Why multiple representations?** — electrode relationships, band interactions, and channel covariance capture different aspects of EEG.
4. **Architecture overview** — use the Mermaid diagram above; describe the two branches and fusion.
5. **Graph branch** — show electrodes as nodes, 13 node features, correlation mask, GATv2, pooling.
6. **Band Transformer** — show five tokens, frequency descriptors, CLS token, 2-layer Transformer; disclose that current inputs share node features across GAT modules.
7. **Riemannian branch** — band-pass → covariance → matrix log → 525-vector → MLP.
8. **Fusion and output heads** — soft gate, EDL classifier, auxiliary classifier, DEC regularizer.
9. **Training** — five folds, 60 epochs, AdamW, cosine schedule, combined loss, best validation checkpoint.
10. **Results** — 81.74% ± 0.62% and macro metrics; show fold bars and confusion matrix.
11. **Error analysis** — Pattern is the weakest class; Pattern→Reading is a prominent confusion.
12. **Limitations and next steps** — window overlap and global scaling; propose grouped evaluation, fold-safe preprocessing, and ablations.

## 11. Speaker notes / terminology in plain language

- **EEG:** electrical signals recorded from scalp electrodes.
- **Node:** one electrode represented by its calculated features.
- **Graph:** a set of electrodes plus a rule describing which electrodes can exchange information.
- **Attention:** a learned weighting mechanism that combines information from other nodes or tokens.
- **Covariance:** a summary of how pairs of channels vary together.
- **Matrix logarithm:** maps a positive-definite covariance matrix into a vector-like representation used by the model.
- **Gate:** learns a two-number weighted blend of the branch embeddings.
- **Macro-F1:** computes F1 separately for each class, then averages classes equally.
- **Balanced accuracy:** average recall across classes.
- **Fold:** one train/validation/test iteration in cross-validation.
- **Data leakage:** information from the evaluation set influences training or preprocessing, making test performance look better than true independent performance.

## 12. Source files and reproducibility references

- Model definition: [`benchmark/models/arch_c.py`](../benchmark/models/arch_c.py)
- Shared GATv2, EDL, DEC, and loss code: [`benchmark/models/shared.py`](../benchmark/models/shared.py)
- Dataset features passed to C: [`benchmark/data/dataset.py`](../benchmark/data/dataset.py)
- Node feature construction: [`benchmark/features/graph_nodes.py`](../benchmark/features/graph_nodes.py)
- Riemannian covariance construction: [`benchmark/features/riemannian.py`](../benchmark/features/riemannian.py)
- Split logic, preprocessing choice, and output recording: [`benchmark/run.py`](../benchmark/run.py)
- Training loop and checkpoint selection: [`benchmark/training/trainer.py`](../benchmark/training/trainer.py)
- Metrics: [`benchmark/training/evaluate.py`](../benchmark/training/evaluate.py)
- Saved result: [`bench_out_C_E_fixed/arch_C_20261006_235202.json`](../bench_out_C_E_fixed/arch_C_20261006_235202.json)
- Earlier project benchmark review: [`results/architecture_benchmark_review.md`](architecture_benchmark_review.md)

### Background references cited by the project

- Veličković et al. (2018), [Graph Attention Networks](https://openreview.net/pdf?id=rJXMpikCZ).
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Barachant et al. (2012), [Multiclass Brain–Computer Interface Classification by Riemannian Geometry](https://doi.org/10.1109/TBME.2011.2172210).


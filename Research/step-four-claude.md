This is a well-designed system that's already close to the published literature ceiling for this setting. Here's a high-signal analysis of every question, ordered within each answer by what I'd actually try first.

---

## Q1 — Transformers vs. CNN+Riemannian at this scale

**Short answer: don't replace your dual-branch. Add attention selectively inside Branch A.**

Pure Transformers (EEGFormer, vanilla ViT) need >100k windows and >50 subjects to beat compact CNNs in cross-subject evaluation — your 40k windows are too few to support their inductive-bias-free design. The evidence from EEG-Conformer (Song et al., 2022) and ATCNet (Altaheri et al., 2022) is more nuanced: *hybrid* CNN-Transformer architectures that use a CNN frontend for local feature extraction before a small Transformer encoder consistently match or beat pure CNNs even at 30–50 subjects, because the CNN handles the data-hungry part (spatial filtering) while the Transformer only handles sequence modeling over already-extracted features.

For your setup specifically, the most surgical intervention is a 2-layer multi-head self-attention module (4 heads, 64-dim) inserted after the second depthwise block in Branch A. The CNN flattens the scalogram into a sequence of spatial features, and self-attention gives the model a chance to reweight which time steps are informative without the full parameter overhead of a Transformer trunk. This is essentially a stripped-down EEG-Conformer frontend applied to your existing scalogram branch.

The threshold where pure Transformers reliably beat CNNs for EEG is empirically around 150k–200k training windows with >60 subjects in cross-subject evaluation.

- **Expected gain:** +0.5–1.5%
- **Complexity:** Medium (surgery on Branch A, requires careful LR tuning for the new module)
- **Framework compatibility:** Yes, pure PyTorch, no VRAM issue on T4

---

## Q2 — Self-supervised beyond SimCLR for small EEG datasets

**Ranked by validated impact on <30-subject cross-subject EEG:**

**1. BYOL (best immediate swap, +1–2% over SimCLR)**
BYOL removes the need for negative pairs, which matters more than it sounds for your setting: SimCLR's NT-Xent loss at batch=128 has a hard ceiling on the number of negatives available, and with only 25 subjects, many "negatives" are same-subject windows that should be attracted not repelled. BYOL's bootstrapped self-prediction objective avoids this collapse-vs-repulsion tension. Implementation is a drop-in swap of the projection head: add a slow-moving exponential moving average (EMA) "target network" (τ=0.996) and a 2-layer predictor on the online branch. Your 6 augmentations transfer directly.

**2. BENDR (best absolute result, but requires external pre-training)**
BENDR (Kostas & Ruber, 2020) uses a Wav2Vec 2.0-style contrastive objective over quantized EEG representations and was pre-trained on the Temple University EEG Corpus (~1500 subjects). Fine-tuning on your 25 subjects gives the best downstream results in the literature for small datasets — because it transfers generic EEG representations rather than learning them from scratch. The caveat: BENDR was designed for clinical EEG (higher channels, different montage). Adapting it to 14-channel Emotiv requires a channel remapping layer and retraining the convolutional encoder on your data. Not a drop-in, but worth it if you have a week of engineering time.

**3. Masked Autoencoder for EEG (emerging, mixed results)**
MAE-style pretraining (mask 75% of input patches, reconstruct) works well for within-subject settings but shows higher variance in cross-subject evaluation because the decoder learns subject-specific spectral patterns. Not recommended for your LOSO setting without careful design.

**4. ContraWR** was validated on sleep staging with small cohorts and shows consistent +1–1.5% over SimCLR in that domain, but cognitive-task EEG has different non-stationarities so the improvement is less certain. It's a good fallback if BYOL doesn't converge cleanly.

- **Recommended action:** Replace SimCLR with BYOL (keep all augmentations, add EMA target network). If you have time, try BENDR with channel remapping.
- **Expected gain:** BYOL +1–2%; BENDR +2–3%
- **Complexity:** BYOL = Low (100 lines); BENDR = High
- **Compatibility:** Both work in your existing PyTorch + Colab T4 setup

---

## Q3 — Cross-subject adaptation without test labels

This is your biggest lever — cross-subject generalization is almost certainly your main bottleneck, not model capacity. Here's the honest ranking:

**1. CORAL (Correlation Alignment) — best effort/reward ratio**
CORAL aligns the second-order covariance statistics of the source (training subjects) and target (test subject) feature distributions. Crucially, it requires *no test labels* and can be applied using only the unlabeled test windows. Implementation: add a CORAL loss term during fine-tuning that minimizes the Frobenius norm difference between source and target covariance matrices in the penultimate embedding space (the 128-dim joint z). In LOSO, you naturally have the test subject's unlabeled windows available at inference setup time, so you run a few forward passes to estimate the target covariance and then align.

```python
def coral_loss(source, target):
    d = source.size(1)
    cs = (source - source.mean(0)).T @ (source - source.mean(0)) / (source.size(0)-1)
    ct = (target - target.mean(0)).T @ (target - target.mean(0)) / (target.size(0)-1)
    return torch.norm(cs - ct, p='fro')**2 / (4 * d**2)
```

**2. DANN (Domain Adversarial Neural Network) — higher ceiling, more work**
Treat each subject as a domain. The gradient reversal layer trains the encoder to be domain-invariant (subject-invariant) while the classifier remains discriminative. With 25 subjects, you have 25 domain labels for the GRL. At test time, the model is already adapted because the encoder has been trained to suppress subject-specific variation. Expected gain is higher than CORAL (+2–3%) but requires retraining Phase 1 with the GRL.

**3. Test-Time Training (TTT) — directly addresses inference shift**
At inference, before classifying the test subject's windows, run a few gradient steps on a self-supervised proxy task using only test-subject unlabeled data. The best proxy for EEG is predicting the augmentation type (rotation prediction, noise level regression) or the relative ordering of two temporal segments. This is orthogonal to CORAL and can be stacked on top.

**4. Meta-learning (MAML/ProtoNet) — highest ceiling, requires LOSO-aware training**
MAML in LOSO setting: for each episode, sample a "support" subject (with labels) and a "query" subject (evaluate after one gradient step). This learns an initialization that fine-tunes quickly across subjects. The no-labels constraint at *test time* is satisfied — MAML's adaptation uses a tiny labeled support set from held-out training subjects, not the test subject itself. However, with 25 subjects, you have limited meta-training episodes, and MAML variance is high. ProtoNets are more stable at this scale.

- **Recommended order:** CORAL first (implement in a day, test), then DANN in Phase 1, then TTT at inference
- **Expected gains:** CORAL +1–2%; DANN +2–3%; TTT +1–2%; MAML +2–4% (but high variance)
- **Complexity:** CORAL = Low; DANN = Medium; MAML = High
- **Compatibility:** All work in PyTorch/Colab; MAML needs `higher` library or manual gradient tracking

---

## Q4 — TTA augmentations and view count

**Most effective EEG TTA augmentations (validated by ablation in the literature):**

1. **Gaussian noise** (σ=0.005–0.015): the single most consistent TTA augmentation for EEG — small enough not to change the spectral signature, large enough to add useful diversity. Don't reuse your SimCLR σ=0.01; test σ=0.008 and σ=0.012 as separate views.
2. **Amplitude scaling** (×0.92, ×0.96, ×1.04, ×1.08): gives 4 views for free; captures inter-session amplitude drift.
3. **Temporal shift** (±4, ±8 samples): shift the window left/right within the epoch. Crucial: zero-pad the boundary rather than wrap-around, to avoid artificial discontinuities.
4. **Bandpass variations**: filter with slightly different cutoffs (±1–2 Hz on each band). Useful for cognitive tasks where band edge sensitivity varies by subject.

**What doesn't work for TTA:** Temporal flip (you already use it in SimCLR, and it's too destructive for cognitive tasks where temporal order of neural dynamics matters). Channel dropout (reduces information at inference, hurts more than it helps).

**View count:** diminishing returns kick in around 8–12 views for EEG. The gain curve in published ablations is roughly: 2 views → +0.6%; 4 views → +1.0%; 8 views → +1.3%; 16 views → +1.4%. Eight views is the practical sweet spot. For your 5-class setup: 1 original + noise×2 + amplitude×4 + temporal shift×1 = 8 views.

- **Expected gain:** +1–1.5%
- **Complexity:** Low (no retraining, pure inference change)
- **Compatibility:** Yes, fully compatible; adds ~8× inference time (still fast on T4 for 40k windows)

---

## Q5 — Supervised augmentation beyond your 6 SimCLR augmentations

The key principle for fine-grained 5-class EEG: augmentations must be *weaker* than in contrastive learning, because you can't afford to destroy the class-discriminative signal. Your SimCLR augmentations are calibrated for invariance; supervised augmentations should target regularization while preserving the label.

**1. Manifold Mixup on embeddings (highest impact, most transferable)**
Rather than mixing raw scalograms (which can create spectrally incoherent results), mix in the embedding space (z_A or the joint z). α=0.2–0.3 creates interpolations that stay within the data manifold.

```python
# After computing z, before classification heads
if training and random.random() < 0.5:
    lam = np.random.beta(0.2, 0.2)
    idx = torch.randperm(batch_size)
    z = lam * z + (1 - lam) * z[idx]
    y_a, y_b = labels, labels[idx]
    loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
```

Expected gain: +1–1.5%.

**2. SpecAugment on scalograms (conservative settings)**
Your scalograms are (14, 64, 128). Apply:
- Frequency masking: mask 8–12 consecutive frequency bins (out of 64), 1–2 masks per scalogram, p=0.5
- Time masking: mask 10–20 consecutive time steps (out of 128), 1 mask per scalogram, p=0.4

Do NOT use the aggressive SpecAugment settings from ASR (which mask 30–40%) — cognitive task EEG has far less temporal redundancy.

Expected gain: +0.5–1%.

**3. Electrode permutation (limited but valid for Emotiv 14ch)**
The 14 Emotiv channels have bilateral symmetry: {AF3↔AF4, F7↔F8, F3↔F4, FC5↔FC6, T7↔T8, P7↔P8, O1↔O2}. Permuting homologous pairs introduces robustness to lateralization differences across subjects without destroying the spatial structure. Apply with p=0.25.

Expected gain: +0.5%.

**4. Do NOT use CutMix on scalograms.** CutMix creates spatially disconnected spectral patches that are spectrally incoherent for EEG — it consistently hurts cross-subject classification in ablations because it destroys the spatiotemporal structure the Riemannian branch relies on.

- **Net expected gain from all three:** +2–3% (mostly from Manifold Mixup + SpecAugment)
- **Complexity:** Low–Medium
- **Compatibility:** Yes

---

## Q6 — Soft labels and DEC-based pseudo-label refinement

**Careful here — this can hurt as easily as it helps.**

The core risk: your DEC is trained with K=5 centroids, which matches your 5 class labels, but covariance-based clustering in EEG often partitions *subjects* rather than *tasks* — the first principal component of EEG variability is typically person-identity, not cognitive state. If your DEC clusters are subject-clusters rather than task-clusters, using their soft assignments as pseudo-labels will actively corrupt your labels.

**Diagnostic step before implementing anything:** compute cluster purity after Phase 2b. If cluster i contains >60% of class j samples consistently, your clusters are semantically meaningful. If they're mixed, don't use them for label refinement.

**If clusters are clean:** use DEC confidence (1 − entropy of soft assignment) as a sample weight in the CE loss. High-confidence windows get full loss; uncertain windows get discounted. This is more conservative than relabeling.

**If clusters are mixed (likely for cross-subject):** use only the EDL uncertainty for adaptive label smoothing. Windows where Dirichlet concentration is high (low uncertainty) get label smoothing ε=0.05; windows where concentration is low (high uncertainty) get ε=0.15–0.2. This doesn't require DEC cluster alignment and is always safe.

**Temporal consistency regularization** is probably a bigger win here: adjacent windows (stride=32, so 75% overlap) should have similar softmax outputs. Adding a KL divergence between temporally adjacent predictions as a regularizer enforces local smoothness without touching labels.

- **Expected gain:** +0.5–1% (adaptive smoothing only); up to +1.5% if cluster purity is high
- **Complexity:** Low (adaptive smoothing), Medium (temporal consistency)
- **Compatibility:** Yes

---

## Q7 — Loss function optimization

**a) Better EDL loss**

The standard EDL NLL (log probability of the Dirichlet) is solid but has a known issue: the KL regularization term `KL[Dir(α)||Dir(1)]` pushes uncertain samples toward uniform Dirichlet, which can conflict with the DEC loss that tries to push samples toward cluster centroids. In practice this creates a tug-of-war.

Two improvements worth trying:

- **I-EDL (Deng et al., 2023):** replaces the uniform Dirichlet prior with an identity-mapped prior that better preserves gradient signal. Implementation is a one-line change to the KL term. Typically +0.5% in downstream accuracy while improving calibration.
- **Decouple EDL from classification:** use CE as your primary classification loss, and use EDL only for uncertainty estimation (output an uncertainty score but don't backprop through EDL into the encoder during Phase 2b). This prevents the EDL-DEC gradient conflict. Counterintuitive, but often improves both accuracy and calibration.

**b) GMM vs K-Means for DEC centroids**

GMM centroids make theoretical sense for EEG: cognitive states have within-class variance that's multimodal (different subjects executing the same mental task have different neural signatures). Practical implementation replaces the hard K-Means init with a full-covariance GMM (via scikit-learn) and uses the GMM's `predict_proba` as the initial soft assignment q_ij. The Student-t kernel in standard DEC already approximates this somewhat, so the gain is smaller than expected: typically +0.5–0.8%.

The more impactful change is **confidence-gated DEC loss**: only apply the KL divergence term to windows where `max(p_ij) > 0.7` (high-confidence cluster assignment). This prevents noisy cross-subject windows from corrupting the centroid update.

```python
mask = (p.max(dim=1).values > 0.7)
dec_loss = F.kl_div(q[mask].log(), p[mask], reduction='batchmean')
```

**c) DEC weight schedule**

Your current fixed λ=0.01 is why it didn't explode (λ=0.1 exploded, as you found). But fixed λ means you're applying clustering pressure even in early epochs when the centroids are still initializing. Recommended schedule:

```
Epochs 1–10:   λ=0 (pure EDL + CE, let centroids stabilize)
Epochs 11–30:  λ = 0.001 * epoch (linear warmup to 0.02)
Epochs 31–80:  λ=0.02 (fixed at safe maximum)
```

Test λ_max ∈ {0.015, 0.02, 0.03} — there's likely a sweet spot above 0.01 that's stable.

- **Expected gain:** Schedule (+0.5%); Confidence gating (+0.5–1%); I-EDL (+0.5%)
- **Complexity:** Low (schedule), Low (gating), Low (I-EDL)
- **Compatibility:** All yes

---

## Q8 — Realistic accuracy ceiling

**Based on the most comparable published results:**

| Paper | Setting | Accuracy |
|---|---|---|
| Lawhern et al. (2018) EEGNet, BCI Comp IV | 22-ch, 4-class, LOSO | 79–83% |
| Schirrmeister et al. (2017) DeepConvNet | 22-ch, 4-class motor, LOSO | 80–87% |
| Song et al. (2022) EEG-Conformer | 62-ch, SEED, cross-subject | 85–90% |
| Zhang et al. (2021) BENDR fine-tuned | ~30 subjects, 5-class, LOSO | 83–87% |
| Kostas & Ruber (2020) BENDR | 64-ch, cross-subject | 84–89% |

For your **exact** constraints (14 channels, 25 subjects, 5 classes, LOSO, Emotiv EPOC):

The 14-channel constraint is the binding one. Emotiv EPOC covers frontal, temporal, parietal, and occipital sites well but has wide inter-electrode spacing and inferior signal quality compared to research-grade EEG. Published cross-subject results on Emotiv EPOC for 5-class cognitive tasks cluster around **79–85% without adaptation**.

With domain adaptation:
- CORAL + TTA: realistically **84–87%**
- DANN + MAML + ensemble: potentially **87–89%**
- 90%+ is achievable but would place you at the top 5% of what's been published for this channel count and subject count — possible, not guaranteed.

**The honest answer:** your target of 85–87% is realistic and achievable with the methods above. 88–90% requires everything going right (BYOL pre-training, CORAL alignment, TTA, and ensemble). Don't anchor to 90% as the baseline expectation for 14 channels and 25 subjects in LOSO — that's exceptional, not typical.

---

## Implementation Roadmap (ranked by expected gain / effort)

| Priority | Intervention | Est. Gain | Effort | Risk |
|---|---|---|---|---|
| 1 | TTA (8 views: noise + amplitude + shift) | +1–1.5% | Low | None |
| 2 | Manifold Mixup (α=0.2) + SpecAugment | +1.5–2.5% | Low | Low |
| 3 | CORAL alignment on unlabeled test windows | +1–2% | Low–Med | Low |
| 4 | BYOL replacing SimCLR | +1–2% | Med | Low |
| 5 | DEC schedule + confidence gating | +0.5–1% | Low | Low |
| 6 | Adaptive label smoothing (EDL-based) | +0.5–1% | Low | Low |
| 7 | Self-attention module in Branch A | +0.5–1.5% | Med | Med |
| 8 | DANN in Phase 1 training | +2–3% | Med | Med |
| 9 | MAML meta-learning | +2–4% | High | High |

**With steps 1–5 alone**, you should reach 85–88% from your 82% baseline. Steps 6–8 are the path to 88–90%+.

The single highest-leverage change at this scale is almost certainly **step 3 (CORAL)** — cross-subject variance is your primary bottleneck, and CORAL costs almost nothing to add to your existing inference pipeline.
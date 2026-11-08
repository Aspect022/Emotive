# Q1. ARCHITECTURE  
Most evidence suggests that pure Transformer models don’t outperform CNNs on small EEG datasets.  EEG signals have short-range temporal features that convolutional models capture well.  For example, a study on neural decoding found CNN‐2D models beat transformer-based ones on limited EEG data, and another showed complex attention models underperform on small (~40 subject) EEG emotion data.  Transformer-based EEG models (e.g. EEG-Conformer) usually require **much more data** (hundreds of subjects/sessions) or large pretrained corpora to edge out CNNs.  With only ~25 subjects and 40k windows, switching to a pure EEG transformer would likely give **minimal gain (≈0–2% or even worse)** but substantially higher complexity (heavy models, need pretraining).  In practice, hybrid CNN–Transformer models (EEG-Conformer/ATCNet/EEGFormer) can yield SOTA on large EEG benchmarks, but at this scale their gains are uncertain.  

**Expected gain:** ~0–2% (likely no change)  
**Complexity:** High (custom architecture, large models)  
**Compatibility:** Works with PyTorch but requires more data/pretraining than available  

# Q2. SELF-SUPERVISED  
On small EEG (<30 subjects), contrastive and masked-autoencoder methods have shown promise. Pure Transformer SSL (like BENDR) relies on massive pretraining (e.g. TUH with 1000+ hours) and often **struggles on small data**.  In contrast, EEG-specific methods validated on small EEG have given measurable boosts: for example, the EEG2Rep masked-autoencoder greatly improved Emotiv-based tasks, outperforming other SSL baselines like BENDR or TS-TCC. Invariance-based SSL (e.g. TS-TCC, BIOT) also outperformed BENDR in tests on small 14-channel datasets.  Another study (ContraWR) saw gains on large sleep datasets, but on small datasets the best gains came from **masked reconstruction or multi-view SSL**. In summary, **masked autoencoders** (e.g. informative masked reconstruction like EEG2Rep) gave the **highest downstream gains** (≈+4–6% in AUROC on Emotiv tasks). Contrastive “global” methods like TS-TCC or multi-modal BIOT gave smaller but consistent boosts, while BENDR’s gains require large corpora and were modest on linear probing.  

**Expected gain:** +3–5% (from SSL pretraining)  
**Complexity:** Medium (add SSL stage, masked AE or contrastive)  
**Compatibility:** Yes – use PyTorch for SSL (e.g. masked AE loss, contrastive loss) on existing data.  

# Q3. SUBJECT ADAPTATION  
Among label-free adaptation methods, **subject-wise normalization** (per-subject batchnorm or “stratified norm”) often yields the biggest lift in cross-subject EEG.  For example, stratified normalization dramatically improved cross-subject emotion recognition (from <90% to 91.6%) by normalizing features per participant.  This suggests calibrating BN stats for each subject at test time can give several % gains. Other methods give smaller boosts: adversarial domain adaptation (DANN/CORAL/MMD) can reduce subject shift but often adds ~1–3% accuracy in practice. Meta-learning (MAML/ProtoNet) can help generalize, but requires careful episodic training and usually adds only a few percent. Test-time adaptation (TTA/TTT) can yield modest improvements (~1–3%) by e.g. refining on unlabeled target data.  In short, **simple subject-specific normalization** is lowest complexity and often most effective for <30 subjects.  

**Expected gain:**  
- *Stratified BN (subject norm)*: +3–5% (ease of calibration)  
- *Domain Adaptation (DANN/CORAL/MMD)*: +1–3% (medium effort)  
- *Meta-Learning (MAML/ProtoNet)*: +1–3% (high effort to implement properly)  
- *Test-Time Adaptation*: +1–3% (low/med effort)  

**Complexity:**  
- Low for BN-per-subject (just collect mean/var on test subject)  
- Medium for DA or TTA (need adversarial loss or test-time loop)  
- High for meta-learning (episodic training, possibly heavy)  

**Compatibility:** All can be done in PyTorch/Colab; BN adaptation is trivial.  

# Q4. TEST-TIME AUGMENTATION (TTA)  
Effective EEG TTA uses lightweight transforms analogous to training augmentations.  Useful TTA transforms include small **temporal shifts**, **additive noise**, minor **amplitude scaling**, or slight **frequency masks** (similar to SpecAugment). Also flipping or shuffling symmetric channels might work if spatial invariances exist. For example, applying a ±10–20 sample time shift and adding low-level Gaussian noise at inference can help average out noise. In practice, using ~3–5 augmented views at inference (averaging predictions) usually captures most benefit; beyond ~5 views returns diminish (as seen in image TTA, where 1 extra view gave +0.7%).  We expect **~1–2% total improvement** from TTA using a handful of views, with marginal gains beyond ~5–10 views.  

**Expected gain:** ~+1–2% (using 3–5 views)  
**Complexity:** Medium (need to generate and infer multiple augmentations)  
**Compatibility:** Yes – just apply augmentations and average in PyTorch loop.  

# Q5. DATA AUGMENTATION  
Beyond the 6 SimCLR augmentations, additional EEG-specific augmentations can help.  **Mixup/CutMix** on the raw signal or scalogram is promising: studies on physiological time series show mixup/cutmix consistently improve performance across datasets.  For example, applying Mixup (α≈0.2–0.4) at ~50% probability can smooth decision boundaries, often giving ~1–3% gain.  **SpecAugment-style masks** on the time–frequency scalograms (randomly masking time bands or frequency bands) can further regularize; setting 1–2 masks of moderate width per sample (p≈0.5) is typical.  **Channel perturbations**: e.g. random dropping or slight permutation of channels (subject to preserving relative topography) can improve robustness.  Many EEG studies also use **time warping or jitter** (small local speed-up/slow-down), though these must be mild.  In practice, combining augmentations (each with ~0.3–0.5 probability) yields small additive gains: e.g. mixup + time shift + noise might cumulatively add ~2–5%.  

**Expected gain:** ~+2–5% (total from combined augmentations)  
**Complexity:** Low (implement in data pipeline; PyTorch readily supports mixup/masks)  
**Compatibility:** Yes – works with scalogram pipeline and raw EEG.  

# Q6. LABEL REFINEMENT  
Using soft labels or adaptive pseudo-labeling can help when tasks overlap.  We already use label smoothing (0.1), which is a soft-label regularization. Additional refinement (e.g. DEC cluster assignments as soft targets) might capture sub-task structure. Related work (PhyDA) shows physiologically-informed label enhancement yields ~+2–3% accuracy on cross-subject emotion tasks by relabeling ambiguous samples.  Thus, using DEC’s student-t assignments to produce soft targets (or iteratively re-clustering and pseudo-labeling) could potentially improve accuracy on borderline examples, but gains are modest.  Given our setup, small accuracy lifts (~+1–3%) might be possible. However, this adds complexity and risk of drift.  

**Expected gain:** +1–3% (as seen in label-correction studies)  
**Complexity:** Medium (requires clustering/pseudo-label pipeline)  
**Compatibility:** Works with PyTorch (integrate DEC outputs into loss or retraining).  

# Q7. LOSS FUNCTION (EDL + DEC)  
- **EDL Loss:** NLL on Dirichlet outputs is standard. Some propose a *KL-based* evidential loss to penalize uncertainty (see Bayesian EDL variants), but literature is not definitive. Using a tempered Bayesian KL term could improve calibration, but gains are unclear.  
- **DEC Centroids:** Instead of k-means, one could model clusters via a Gaussian Mixture Model in latent space, yielding probabilistic centroids. GMM centroids might better capture class distributions than hard k-means, potentially improving clustering. This adds complexity (estimating covariance).  
- **DEC λ Schedule:** Rather than fixed λ, we recommend gradually increasing the DEC (clustering) weight. For example, keep λ small (0) during initial fine-tuning, then ramp λ up to 0.01–0.1 in later epochs. A linear or cosine annealing schedule for λ can stabilize training. Empirically, a **warm-up** where DEC loss starts after some epochs avoids loss explosion (we saw λ=0.1 blew up). A schedule (λ: 0→0.01 over 30 epochs, then 0.01→0.1 slowly) is a good test.  

**Expected gain:** Uncertain; likely small (<+2%) from tweaking EDL/DEC.  
**Complexity:** Medium (tuning loss schedules and cluster models)  
**Compatibility:** Yes – adjust loss computation in existing PyTorch code.  

# Q8. REALISTIC CEILING  
With only 25 subjects and 14 channels, cross-subject generalization is inherently limited. Published results on similar setups rarely exceed the mid-80%s. For instance, multi-class mental-task EEG classification often saturates below 80–85%. One report (5-class mental tasks) got only **~75%** accuracy, and emotional/affective cross-subject tasks typically peak in the low 80%s (even with larger data). Surveying cross-subject EEG studies, training on one group and testing on unseen subjects frequently drops performance dramatically (e.g. from ~95% to ~60% on some tasks). In our case, 90% accuracy is **likely unattainable**; a more realistic ceiling is around **84–86%** based on similar multi-task EEG results.  In summary, expecting ~5–10% absolute gain over ~82% is optimistic; literature suggests gains beyond ~86% are very difficult without more data or labels.  

**Sources:** Comparable multi-class EEG studies (Sensors 2014) report 5-way task accuracies ~75%, and label-enhancement papers show only +2–3% improvements, implying ~84–86% is a practical ceiling.  


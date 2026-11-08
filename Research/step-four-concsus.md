# **EEG Accuracy** Upgrade Priorities

Your **best path from ~82% to 85–90%+** is not a full architecture swap; it is masked-SSL pretraining, unlabeled subject adaptation, and safer supervised augmentation, with **90% unlikely** under 25 subjects, 14 channels, 5 classes, and LOSO evaluation.

## Highest-Impact Changes

| Method | Expected Gain | Complexity | Colab/T4 Fit | Why It Ranks High |
|---|---|---:|---:|---|
| **Masked autoencoder pretraining** | **+2–5%** | Medium | Yes | MAE-style EEG pretraining improved downstream accuracy by about 5% in small-label settings, and frequency-domain masking can outperform augmentation-heavy contrastive setups  (Chien et al., 2022; Wu et al., 2022; Geenjaar & Lu, 2024)|
| **Unsupervised domain adaptation** | **+1.5–4%** | High | Yes | Cross-subject EEG domain shift is large, and class-aware or global-to-local alignment outperformed earlier DA baselines in LOSO settings  (Duan et al., 2020; Jiménez-Guarneros & Fuentes Pineda, 2023; Li et al., 2022)|
| **Light supervised augmentation** | **+1–3%** | Low | Yes | EEG augmentation reliably helps in low-data regimes, but the best transform is task-specific rather than universal  (Rommel et al., 2022; Chen et al., 2026; Zhang et al., 2021)|
| **Transformer hybrid, not pure replacement** | **0–2%** | Medium | Yes | EEG Conformer and related hybrids often beat CNN baselines by adding global context, but pure transformers are more data-sensitive and cross-subject gains are inconsistent  (Song et al., 2022; Song et al., 2023; Wei et al., 2023)|
| **Soft-label refinement** | **0.5–2%** | Medium | Yes | Pseudo-label rectification and class-aware alignment helped target-domain decoding when labels were noisy or missing  (Jiménez-Guarneros & Fuentes Pineda, 2023; Li et al., 2022)|

**Figure 1:** Highest-impact methods for cross-subject EEG accuracy gains

## Architecture

A full **EEG Transformer replacement** is unlikely to be the highest-yield first move at your scale. Conformer-style hybrids beat EEGNet- and ConvNet-like CNN baselines by adding self-attention on top of local convolutional features, with average gains around 4–5% over CNN baselines in their benchmarks  (Song et al., 2022).

The evidence does not support a clean **minimum dataset size threshold** where transformers start winning. Several papers instead say the advantage depends on architecture design, feature input, and whether temporal context or graph structure is modeled, while larger-data benefits are more plausible than guaranteed  (Zhang et al., 2021; Ding et al., 2024; Geenjaar & Lu, 2024).

- **Recommendation:** keep your dual-branch model and replace only Branch A with a **small Conformer block** after the CNN embedding, not a pure token-only encoder  (Song et al., 2022).
- Use **2–4 attention heads**, shallow depth, and preserve the Riemannian branch, since cross-subject variance remains a central problem even for transformers  (Duan et al., 2020; Song et al., 2023).
- Expected gain is **+0.5–2%**, mainly if SimCLR or MAE already improves representation quality; otherwise the transformer may overfit  (Song et al., 2022; Kostas et al., 2021).

## Self-Supervised Learning

Among the SSL options you named, **masked autoencoding** looks strongest for your regime. MAEEG reported about a **5% downstream accuracy increase** with limited labels, and performance depended strongly on masking ratio and concentrated masking patterns  (Chien et al., 2022).

BENDR shows that pretraining reduces overfitting and usually beats training the same model from scratch, but it was not consistently state of the art on every downstream task  (Kostas et al., 2021). Newer masked-frequency approaches such as Neuro-BERT and MAE-EEG-Transformer argue that reconstruction in the Fourier domain or masked signal space gives large downstream gains without reliance on handcrafted augmentations  (Wu et al., 2022; Cai & Zeng, 2024).

- Replace SimCLR pretraining with **masked reconstruction on raw EEG**, masking **40–60%** of temporal patches, with some masks concentrated rather than uniformly random  (Chien et al., 2022).
- Add a **frequency-domain reconstruction head** or Fourier inversion objective, because frequency and phase structure were specifically proposed as informative for neurological signals  (Wu et al., 2022).
- Expected gain over supervised baseline: **+2–5%**; over a well-tuned SimCLR run: more likely **+1–3%**  (Chien et al., 2022; Geenjaar & Lu, 2024).

## Subject Adaptation

For **label-free target-subject adaptation**, the strongest evidence favors **unsupervised domain adaptation**, especially methods that move from global alignment early to class-aware local alignment later. Global Adaptive Transformer improved over DRDA by **1.84% average accuracy** on BCI-IV 2a, and DDA/MFA-LR reported stronger cross-subject results by explicitly aligning class structure and correcting pseudo-labels  (Song et al., 2023; Li et al., 2022; Jiménez-Guarneros & Fuentes Pineda, 2023).

The meta-learning paper in this set improved performance when **some target-subject data** was available for adaptation, not in a fully calibration-free setting  (Duan et al., 2020).

- Add a **DANN/CORAL-style subject discriminator** on the fused embedding, then switch in later epochs to **class-conditional alignment** using high-confidence pseudo-labels.
- Use a **ramp schedule**: adaptation weight 0 for 5–10 epochs, then linearly to full weight by epoch 30, mirroring the coarse-to-fine DA literature  (Li et al., 2022).
- Expected gain: **+1.5–4%**. Pure BN-stat updates at inference are lower-complexity but weaker, and this paper set does not give strong evidence they are the best option.

## Augmentation, Labels, and Losses

For supervised training, the literature supports **online, lightweight augmentations** and warns that augmentation efficacy is task-specific. Time shift, amplitude scaling, and Gaussian noise gave consistent gains with negligible overhead, while broader surveys found no single universally best transform  (Chen et al., 2026; Rommel et al., 2022).

EEG-specific augmentation can add around **3%** in MI settings, and adversarial augmentation or cut-and-concatenate approaches can help small datasets, though evidence is less directly matched to your 5-class cognitive task setting  (Zhang et al., 2021; Ali et al., 2022; Al-Saegh et al., 2021).

- Supervised recipe: apply **one augmentation per window** with total probability **0.5–0.7**; favor mild time shift, amplitude scaling, noise, and frequency masking online.
- Add **SpecAugment-style time/frequency masking** on scalograms and test **mixup only on embeddings**, not raw EEG, to avoid unrealistic channel mixtures; expected gain **+1–2%**.
- For DEC, keep **K-means init**, but use a **λ schedule** from 0 to **0.01** after supervised convergence; the literature on dynamic alignment and your own λ=0.1 instability both argue against strong early clustering pressure  (Li et al., 2022).

A safer label-refinement variant is to use **confidence-weighted soft targets** only when DEC and EDL agree. The closest evidence here comes from pseudo-label rectification in DA, not direct proof for DEC on mental-task EEG, so the likely gain is modest at **+0.5–2%** and failure risk is real if early clusters are noisy  (Jiménez-Guarneros & Fuentes Pineda, 2023; Li et al., 2022).

Under constraints close to yours, **84–86% appears realistic**, while **90% is possible mainly under easier protocols, more channels, fewer classes, subject-dependent settings, or more favorable splits**  (Raza & Yusoff, 2026; Song et al., 2023; Ding et al., 2024; Wei et al., 2023; Ali et al., 2022).

**Priority order:** 1) MAE-style SSL, 2) unsupervised subject adaptation, 3) mild supervised augmentation, 4) shallow Conformer fusion block, 5) soft-label refinement, 6) DEC scheduling. That combination is the most evidence-backed route to move your EEG system from **~82% toward 85–88%**, whereas **90%+** is not well supported for 25-subject, 14-channel, 5-class **LOSO EEG**.
 
_These search results were found and analyzed using Consensus, an AI-powered search engine for research. Try it at https://consensus.app. © 2026 Consensus NLP, Inc. Personal, non-commercial use only; redistribution requires copyright holders’ consent._
 
## References
 
Al-Saegh, A., Dawwd, S. A., & Abdul-Jabbar, J. (2021). CutCat: An augmentation method for EEG classification. *Neural networks : the official journal of the International Neural Network Society, 141*, 433-443. https://doi.org/10.1016/j.neunet.2021.05.032
 
Ali, O., Saif-Ur-Rehman, M., Dyck, S., Glasmachers, T., Iossifidis, I., & Klaes, C. (2022). Enhancing the decoding accuracy of EEG signals by the introduction of anchored-STFT and adversarial data augmentation method. *Scientific Reports, 12*. https://doi.org/10.1038/s41598-022-07992-w
 
Cai, M., & Zeng, Y. (2024). MAE-EEG-Transformer: A transformer-based approach combining masked autoencoder and cross-individual data augmentation pre-training for EEG classification. *Biomed. Signal Process. Control., 94*, 106131. https://doi.org/10.1016/j.bspc.2024.106131
 
Chen, R., X., Li, X., Sui, L., Maeda, T., Chen, Q., & Cao, J. (2026). EEG Signal Classification with Data Augmentation for Epileptic Focus Localization and Deep Sleep Detection. *Sensors (Basel, Switzerland), 26*. https://doi.org/10.3390/s26020474
 
Chien, H., Goh, H., Sandino, C. M., & Cheng, J. Y. (2022). MAEEG: Masked Auto-encoder for EEG Representation Learning. *ArXiv, abs/2211.02625*. https://doi.org/10.48550/arxiv.2211.02625
 
Ding, Y., Tong, C., Zhang, S., Jiang, M., Li, Y., Lim, K., & Guan, C. (2024). EmT: A Novel Transformer for Generalized Cross-Subject EEG Emotion Recognition. *IEEE Transactions on Neural Networks and Learning Systems, 36*, 10381-10393. https://doi.org/10.1109/tnnls.2025.3552603
 
Duan, T., Shaikh, M. A., Chauhan, M., Chu, J., Srihari, R., Pathak, A., & Srihari, S. (2020). Meta Learn on Constrained Transfer Learning for Low Resource Cross Subject EEG Classification. *IEEE Access, 8*, 224791-224802. https://doi.org/10.1109/access.2020.3045225
 
Geenjaar, E., & Lu, L. (2024). CiTrus: Squeezing Extra Performance out of Low-data Bio-signal Transfer Learning. *ArXiv, abs/2412.11695*. https://doi.org/10.48550/arxiv.2412.11695
 
Jiménez-Guarneros, M., & Fuentes Pineda, G. (2023). Learning a robust unified domain adaptation framework for cross-subject EEG-based emotion recognition. *Biomed. Signal Process. Control., 86*, 105138. https://doi.org/10.1016/j.bspc.2023.105138
 
Kostas, D., Aroca-Ouellette, S. T., & Rudzicz, F. (2021). BENDR: Using Transformers and a Contrastive Self-Supervised Learning Task to Learn From Massive Amounts of EEG Data. *Frontiers in Human Neuroscience, 15*. https://doi.org/10.3389/fnhum.2021.653659
 
Li, Z., Zhu, E., Jin, M., Fan, C., He, H., Cai, T., & Li, J. (2022). Dynamic Domain Adaptation for Class-Aware Cross-Subject and Cross-Session EEG Emotion Recognition. *IEEE Journal of Biomedical and Health Informatics, 26*, 5964-5973. https://doi.org/10.1109/jbhi.2022.3210158
 
Raza, A., & Yusoff, M. Z. (2026). An MAML-Based Lightweight Neural Network With Domain Adaptation for Cross-Subject and Generalized EEG-Based Motor Imagery Classification. *IEEE Sensors Letters, 10*, 1-4. https://doi.org/10.1109/lsens.2026.3650795
 
Rommel, C., Paillard, J., Moreau, T., & Gramfort, A. (2022). Data augmentation for learning predictive models on EEG: a systematic comparison. *Journal of Neural Engineering, 19*. https://doi.org/10.1088/1741-2552/aca220
 
Song, Y., Zheng, Q., Liu, B., & Gao, X. (2022). EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization. *IEEE Transactions on Neural Systems and Rehabilitation Engineering, 31*, 710-719. https://doi.org/10.1109/tnsre.2022.3230250
 
Song, Y., Zheng, Q., Wang, Q., Gao, X., & Heng, P. (2023). Global Adaptive Transformer for Cross-Subject Enhanced EEG Classification. *IEEE Transactions on Neural Systems and Rehabilitation Engineering, 31*, 2767-2777. https://doi.org/10.1109/tnsre.2023.3285309
 
Wei, Y., Liu, Y., Li, C., Cheng, J., Song, R., & Chen, X. (2023). TC-Net: A Transformer Capsule Network for EEG-based emotion recognition. *Computers in biology and medicine, 152*, 106463. https://doi.org/10.1016/j.compbiomed.2022.106463
 
Wu, D., Li, S., Yang, J., & Sawan, M. (2022). Neuro-BERT: Rethinking Masked Autoencoding for Self-Supervised Neurological Pretraining. *IEEE Journal of Biomedical and Health Informatics, 30*, 970-980. https://doi.org/10.1109/jbhi.2024.3415959
 
Zhang, C., Kim, Y.-K., & Eskandarian, A. (2021). EEG-inception: an accurate and robust end-to-end neural network for EEG-based motor imagery classification. *Journal of Neural Engineering, 18*. https://doi.org/10.1088/1741-2552/abed81
 

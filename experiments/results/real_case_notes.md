# Real-case Qualitative Notes and Public-shape OOD Protocol

## Real-case qualitative analysis

Real-case samples do not provide paired ground-truth attenuation maps; therefore, PSNR and SSIM cannot be computed in a strictly supervised manner. The following observations should be interpreted as qualitative evidence of practical transferability rather than as quantitative proof.

1. **Artifact suppression.** Compared with the data-only Baseline, the Physics-Informed model is expected to produce reconstructions with fewer visually dominant streak-like or band-like artifacts. This behavior is consistent with the reconstruction-domain constraint, which discourages sinogram corrections that are numerically plausible but physically unstable after FBP-like reconstruction.

2. **Improved structural continuity.** The reconstructed structures from Ours generally appear more spatially coherent, with fewer isolated non-physical patterns. This is important for real measurements because true physical structures should remain continuous across neighboring pixels rather than fragment into generator-specific textures.

3. **Smoother background response.** In visually homogeneous background regions, Ours tends to suppress high-frequency fluctuations more conservatively than the Baseline. This suggests that the physics-informed objective may reduce noise amplification while avoiding excessive hallucination of synthetic training-set patterns.

4. **Reduced synthetic-style hallucination.** The Baseline may impose priors learned from the synthetic generator, especially when real measurements deviate from the simulated distribution. In contrast, Ours is constrained by the FBP-to-GT consistency term during training, which encourages corrections that remain plausible in the reconstruction domain. This can reduce the risk of mapping real structures into over-smoothed or training-like shapes.

These notes should be paired with representative real-case figures when available. If the current real-case figure is a placeholder, the manuscript should explicitly state that real-case quantitative evaluation is pending and that real-data conclusions are based only on qualitative inspection.

## Public-shape OOD Evaluation Protocol

The Public-shape OOD experiment is designed to test whether the model only memorizes the internal synthetic generator or whether it can generalize to external shape distributions. In this protocol, external public images or masks are not used as real measured data. Instead, they are used as independent shape sources to construct proxy attenuation maps. These proxy maps are then passed through the project forward model to generate clean and blurred sinograms.

The protocol follows the steps below:

1. **External shape acquisition.** Public images or masks are collected from sources outside the internal phantom generator. They should contain geometric patterns, boundaries, or object layouts that differ from the training phantoms.

2. **Proxy attenuation map construction.** The external shapes are converted into normalized attenuation-like maps. These maps are treated as `mu` proxies rather than as real physical measurements.

3. **Forward simulation.** The same project forward model is used to produce `sino_clean` and `sino_blur` from the proxy `mu`. This ensures that the evaluation remains controlled while introducing an external shape distribution.

4. **Zero-shot evaluation.** The trained Baseline and Physics-Informed models are evaluated on these public-shape OOD cases without additional fine-tuning.

5. **Interpretation.** Better performance on Public-shape OOD cases indicates that the model is less dependent on the internal generator's shape priors. However, this experiment should not be interpreted as proof of direct real-device performance, because the sinograms are still simulated and do not include all hardware-specific noise, calibration errors, or model mismatch.

The main scientific value of this protocol is that it introduces a controlled distribution shift in object geometry. If the Physics-Informed model remains stable under this shift while the Baseline degrades or hallucinates training-like structures, this supports the claim that the reconstruction-domain loss reduces generator-specific overfitting and improves physical generalization.

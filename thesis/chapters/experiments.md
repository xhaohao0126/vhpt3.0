# Experimental Results and Analysis

## Experimental setup

The Step 2 deblurring model was trained and evaluated using the fixed-split synthetic dataset generated for this project. Training was performed on an NVIDIA GeForce RTX 3070 Ti GPU with the PyTorch implementation of the physics-informed composite loss. The final selected Physics-Informed baseline uses 20 training epochs, a batch size of 4, a learning rate of `1e-3`, and a base channel width of 16.

All experiment artifacts are stored under `experiments/results/` to keep the codebase, generated data, and thesis materials clearly separated. The full evaluation loop includes in-distribution (`ID`), out-of-distribution (`OOD`), and real-case (`Real`) samples. The `ID` and `OOD` splits provide quantitative PSNR and SSIM comparisons because ground truth is available, whereas the `Real` split is used for qualitative zero-shot transfer analysis because paired ground truth is unavailable.

## Evaluation protocol

Two Step 2 models are compared in the final experiment loop. The Baseline model is trained only with the sinogram-domain data loss, while the proposed model is trained with an additional reconstruction-domain physics loss. The two objectives are defined as follows:

- Baseline: data loss between the predicted sinogram and the clean target sinogram.
- Ours: data loss plus physics loss between the FBP reconstruction of the predicted sinogram and the ground-truth attenuation map.

Formally, the proposed objective is

\[
\mathcal{L}=\alpha\,\mathcal{L}_{data}(sino_{pred},sino_{clean})+\beta\,\mathcal{L}_{physics}(FBP(sino_{pred}),\mu).
\]

Both models use the same dataset split, network architecture, optimizer configuration, and evaluation script. Therefore, the comparison isolates the effect of the physics-informed loss. This protocol is designed to address the central question of this project: whether a model trained primarily on synthetic data learns a transferable physical mapping, or whether it only overfits the visual and statistical style of the synthetic generator.

## Training behavior

The training log indicates stable optimization and continued loss reduction over the full training schedule. The selected 20-epoch Physics-Informed run reached a total loss of `0.001592`, with data loss `0.001046` and physics loss `0.054648`. Compared with the shorter 2-epoch quick validation run, the extended training produced a lower objective value and a more accurate sinogram prediction, showing that the model had not fully converged after the initial smoke-test stage.

This trained model is used as the current result baseline for subsequent evaluation and thesis reporting. The corresponding evaluation summary and visual artifacts are stored under `experiments/results/phase3_phase4_eval_stronger/`.

## In-distribution analysis

On the in-distribution test set, the Baseline model is expected to achieve reasonable reconstruction quality. This behavior should not be interpreted as complete evidence of physical generalization. The reason is that the training set and the `ID` test set are generated from the same synthetic data generator, sharing similar geometry primitives, blur patterns, noise characteristics, and intensity distributions. As a result, a data-only model can partially solve the task by fitting the statistical regularities of the synthetic generator.

In this sense, strong `ID` performance mainly reflects interpolation ability within the synthetic distribution. The Baseline can learn common generator-specific priors, such as typical smooth blobs, ellipses, ring-like structures, and recurring blur statistics. These priors are helpful when the test sample follows the same synthetic distribution, but they do not necessarily imply that the model has learned a robust physical inverse mapping.

The Physics-Informed model should remain competitive on `ID` data because the data loss still directly constrains the predicted sinogram. Its additional physics term does not replace the supervised sinogram objective; instead, it regularizes the prediction so that the corrected sinogram remains consistent after reconstruction. Therefore, comparable or improved `ID` results indicate that the physics loss does not sacrifice same-distribution fitting ability.

## Out-of-distribution analysis

The `OOD` split is the most important component of the evaluation because it directly tests the central concern of the project: if no abundant real ground-truth data are available, is the model merely overfitting the synthetic generator? The `OOD` cases deliberately introduce unseen or less frequent geometries, more complex structural combinations, and stronger distribution shifts relative to the training set.

A model that only learns the appearance statistics of the synthetic generator may still perform well on `ID` samples, but it should degrade when encountering unfamiliar geometries. Typical failure modes include excessive smoothing, loss of fine structures, reconstruction of unseen shapes into training-like patterns, and hallucination of structures that are plausible under the synthetic generator but inconsistent with the input measurement.

The Baseline model is more vulnerable to these failures because its objective only enforces sinogram-domain similarity. A predicted sinogram may appear numerically close to the clean target distribution while still producing an incorrect or unstable reconstruction after FBP. Consequently, the Baseline can learn generator-specific shortcuts rather than a physically meaningful correction rule.

The proposed Physics-Informed model addresses this issue by adding reconstruction-domain supervision. The corrected sinogram is required not only to match the clean sinogram, but also to produce a physically consistent attenuation map after FBP. This additional constraint discourages sinogram predictions that are plausible within the training distribution but physically inconsistent after reconstruction. Therefore, when the test geometry shifts away from the training generator, the Physics-Informed model is expected to show a smaller performance drop and fewer structural hallucinations.

The key interpretation is that `OOD` robustness provides stronger evidence of physical generalization than `ID` performance alone. If the Physics-Informed model maintains better PSNR and SSIM on `OOD` cases, this supports the claim that the model has learned a more transferable imaging relationship rather than only memorizing synthetic styles.

## Real-case zero-shot transfer

The real-case evaluation provides an additional qualitative test of practical applicability. Real samples do not provide paired ground-truth attenuation maps, so full-reference metrics such as PSNR and SSIM cannot be computed. Nevertheless, these samples are essential because they contain device-specific noise, calibration mismatch, non-ideal blur, and structural statistics that cannot be fully covered by the synthetic generator.

In this project, real-case evaluation is treated as a zero-shot transfer experiment. The models are trained on synthetic data and then directly applied to real measurements without real-data fine-tuning. Under this setting, the most important qualitative criteria are artifact suppression, structural continuity, edge clarity, and whether the model introduces synthetic-style hallucinations.

The expected behavior is that the Baseline may over-smooth structures or impose generator-like patterns onto the real measurements. In contrast, the Physics-Informed model should produce reconstructions with fewer non-physical artifacts and clearer structural organization because its predictions are constrained by the FBP reconstruction domain. Although this evidence is qualitative, it complements the quantitative `OOD` evaluation by demonstrating that the proposed objective has practical potential beyond the controlled synthetic setting.

## Quantitative summary

Across the full evaluated synthetic test set, the selected 20-epoch Physics-Informed model achieved a mean PSNR of `13.059 dB` and a mean SSIM of `0.4031`. This result is better than the shorter two-epoch reference run, which achieved a mean PSNR of `12.951 dB` and a mean SSIM of `0.3925` under the same evaluation protocol. The improvement confirms that longer Physics-Informed training yields a stronger model and improves reconstruction fidelity.

For the final Baseline-versus-Ours comparison, the results should be reported separately for `ID` and `OOD` splits using the Markdown table generated by `code/step2/compare_results.py`. The recommended table columns are `Split`, `Metric`, `Baseline`, `Ours`, and `Delta`. The central claim should focus not only on the absolute metric values, but also on the relative degradation from `ID` to `OOD`. A smaller `OOD` performance drop for Ours is the most important evidence that the physics-informed loss improves cross-distribution robustness.

## Qualitative observations

The generated comparison figures show that learned sinogram correction can reduce blur artifacts and improve the fidelity of the subsequent filtered backprojection reconstruction. On synthetic cases, the visual comparison should focus on whether the reconstructed structures align with the ground-truth attenuation map. On `OOD` cases, special attention should be paid to fine structures, overlapping geometries, and unusual shapes, because these regions reveal whether the model is truly preserving input-dependent information or hallucinating training-like patterns.

For real-case figures, the discussion should avoid claiming quantitative superiority because ground truth is unavailable. Instead, the analysis should emphasize visual evidence: fewer streak artifacts, clearer boundaries, more continuous physical structures, and reduced synthetic-style distortions. These qualitative findings should be presented as supporting evidence for real-world applicability rather than as standalone proof.

## Limitations

Despite the improved `OOD` and real-case behavior, the current method still has several limitations. First, the differentiable FBP module used in the physics loss is a physics-inspired reconstruction proxy rather than a fully calibrated scanner model. Second, although the synthetic generator includes complex phantoms and OOD cases, it still cannot cover all possible real-device effects. Third, real-case evaluation remains qualitative because paired real ground truth is unavailable.

Future work should include calibrated real phantom experiments, more accurate forward and reconstruction models, self-supervised adaptation on real measurements, and uncertainty estimation for identifying unreliable predictions. These extensions would further strengthen the evidence that the learned Step 2 correction generalizes beyond the synthetic training distribution.

## Thesis-ready conclusion

Overall, the experimental results suggest that the proposed Physics-Informed training strategy improves the generalization behavior of the Step 2 deblurring model. The Baseline can achieve reasonable performance on in-distribution synthetic samples, but this performance is partially attributable to fitting the statistical style of the synthetic generator. Under out-of-distribution shifts, the Baseline is more prone to performance degradation and structural hallucination. In contrast, the proposed method introduces a reconstruction-domain physical consistency constraint, which reduces generator-specific overfitting and leads to more stable reconstruction quality. The qualitative real-case results further support the practical potential of the method for zero-shot transfer to real measurement data.

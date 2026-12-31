# Reliable Handwritten Digit Recognition Under Input Noise

## Research Question
How can a lightweight linear AI model (`LogisticRegression`) remain reliable when its handwritten digit image inputs become noisy, using noise-augmented training and confidence-based review gating?

## Source Reference
- Bishop, C. M. (1995). *Training with Noise is Equivalent to Tikhonov Regularization.* Neural Computation, 7(1), 108–116. [https://doi.org/10.1162/neco.1995.7.1.108](https://doi.org/10.1162/neco.1995.7.1.108)
- **Core Idea:** Adding zero-mean uncorrelated noise to training inputs is equivalent (to second order in noise amplitude) to generalized Tikhonov regularization that penalizes sensitivity of the model mapping to input perturbations.
- **Problem Addressed:** Models trained strictly on clean data can learn overly sharp decision boundaries that fail under sensor noise or quantization artifacts.

## Hypothesis
Augmenting only the training split with Gaussian-noisy copies of the training images (`mean=0, std=0.20`, clipped to `[0, 1]`) will improve classification accuracy on noisy validation and test images while keeping clean accuracy competitive, compared to a clean-only baseline.

## Method
- **Dataset:** scikit-learn `load_digits()` (`1,797` samples, `8 × 8` grayscale images). Pixel values are divided by `16.0` to lie in `[0, 1]` and flattened to `64` features. Original row indices (`0..1796`) are kept as `case_id`.
- **Train / Validation / Test Split (No Leakage):** Stratified `60/20/20` split with `seed=42` (`20%` test first, then `25%` of the remainder for validation). Case IDs are sorted within each split and asserted pairwise disjoint covering all `1,797` samples.
- **Noise Generation:** Zero-mean Gaussian noise (`mean=0, std=0.20`), generated with a fresh `np.random.default_rng(42)` per split, clipped to `[0, 1]`. Both models receive identical clean and noisy validation/test sets.
- **Baseline Model:** `LogisticRegression(max_iter=1000, random_state=42)` trained strictly on clean training data.
- **Controlled Change:** Append one Gaussian-noisy copy of `X_train` (`std=0.20`, clipped to `[0, 1]`, fresh `default_rng(42)`) to the training set while keeping the model class, hyperparameters, splits, and evaluation noise identical.
- **Confidence Gate & Input Validation:** `predict_digit_with_review(image_8x8)` validates numeric non-boolean dtype, exact shape `(8, 8)`, no NaN/Inf values, and pixel values within `[0, 1]`. It returns `predicted_digit`, `confidence` (max softmax probability), and `ACCEPT` or `REVIEW` based on a model and threshold frozen strictly on validation data before touching the test set.
- **Reproducibility:** Refitting with the same seed and training data is asserted to produce identical predictions.

## Results Table

| Model | Val Acc (Clean) | Val Acc (Noisy) | Test Acc (Clean) | Test Acc (Noisy) | Mean Latency (20 clean val images, 5 warm-up) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`LogisticRegression`) | `0.9722` | `0.9139` | `0.9556` | `0.9222` | `0.3875 ms` (Std `0.2049 ms`, P95 `0.6871 ms`) |
| Noise-Augmented (`LogisticRegression`) | `0.9750` | `0.9333` | `0.9556` | `0.9333` | `0.6873 ms` (Std `0.2904 ms`, P95 `1.2822 ms`) |

*Noise-Augmented change vs. Baseline:* Validation clean `+0.0028`, validation noisy `+0.0194`, test clean `0.0000`, test noisy `+0.0111`.

## Validation Gate Details (Frozen Before Test Evaluation)
- **Selected Model:** `Noise-Augmented`
- **Selected Threshold (`τ`):** `0.55`
- **Noisy Validation Total:** `360`
- **Noisy Validation Cases Sent to `REVIEW`:** `34 / 360` (`9.44%`)
- **Noisy Validation Cases `ACCEPT`ed:** `326 / 360` (`90.56%`)
- **Wrong Predictions Among `ACCEPT`ed Validation Cases:** `13` (selective accuracy: `96.01%`)

## Three Inspected Validation Cases (Baseline on Noisy Val)

| Case ID | True Label | Predicted Label (Noisy) | Confidence | Status |
| :---: | :---: | :---: | :---: | :---: |
| `17` | `7` | `4` | `0.4209` | `ERROR` |
| `1` | `1` | `1` | `0.9787` | `CORRECT` |
| `7` | `7` | `7` | `0.9581` | `CORRECT` |

## Held-Out Test Outputs (Noisy Test, `n = 360`)
- **`ACCEPT` Coverage:** `93.61%` (`337 / 360`)
- **`REVIEW` Rate:** `6.39%` (`23 / 360`)
- **Selective Accuracy (`ACCEPT` subset):** `0.9496`
- **Accuracy on `REVIEW` subset:** `0.6957`
- **Normal Prediction Demo:** `{'predicted_digit': 1, 'confidence': 0.997371, 'decision': 'ACCEPT'}`
- **`REVIEW` Case Demo:** `{'predicted_digit': 7, 'confidence': 0.467096, 'decision': 'REVIEW'}`
- **Invalid Input Demos:** Shape `(4, 4)`, out-of-range value `1.5`, `NaN`, and non-numeric string dtype all raised `ValueError` as expected.

## Practical Trade-offs
- **Accuracy vs. Noise Robustness:** Adding noisy training copies improved noisy accuracy on both validation (`0.9139 → 0.9333`) and test (`0.9222 → 0.9333`) while maintaining clean test accuracy (`0.9556`), at the cost of doubling the training set size.
- **Coverage vs. Risk:** Freezing `τ = 0.55` on validation routed `6.39%` (`23/360`) of noisy test images to `REVIEW`, where accuracy dropped to `0.6957`, raising accuracy on the `ACCEPT`ed `93.61%` (`337/360`) subset to `0.9496` vs. `0.9333` overall.
- **Latency vs. Reliability:** Both models run in under `1 ms` per image on CPU (`0.3875 ms` baseline vs. `0.6873 ms` noise-augmented), so validation checks and confidence gating add minimal runtime cost.

## Limitations
- Evaluated only on low-resolution (`8 × 8`) scikit-learn Digits with synthetic i.i.d. Gaussian noise (`std=0.20`). Real-world corruptions such as rotation, occlusion, salt-and-pepper noise, or domain shift are not tested.
- Linear logistic regression cannot capture complex spatial invariances compared to convolutional models.
- Maximum softmax probability can still be overconfident on out-of-distribution inputs without explicit probability calibration.

## Dependencies
- Python 3.10+ (tested locally on Python 3.13.15)
- `numpy`
- `scikit-learn`
- `matplotlib`
- `ipykernel` / `jupyter`

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook noisy_digit_reliability.ipynb
```
## AI-Use Disclosure
AI assistance (Gemini) was used to help structure the Jupyter Notebook implementation, debug the VS Code kernel/environment setup, draft this `README.md`, and guide the Git/GitHub workflow. All code execution, output verification, metric recording, and final submission checks were performed locally by the author.
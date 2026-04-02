# HAM10000 — `cnn_resnetish` run interpretation (notes)

## Data reality check (why this dataset is hard)
- **Severe imbalance**: `nv` is ~67% of all samples, while `df` and `vasc` are ~1–1.5%.
- This makes **accuracy misleading**; the more meaningful summary is **macro-F1** and **per-class recall/precision**.

## Split + weighting (what your setup encourages)
- **Stratified split**: train/val/test keep similar class proportions (good).
- **Class weights used** (from your run):
  - `df` ≈ 12.36, `vasc` ≈ 10.12 (very large)
  - `nv` ≈ 0.21 (heavily down-weighted)
- Interpretation: this typically **increases minority recall**, but can also **increase false positives** for rare classes and reduce `nv` recall.

## Training curves (loss + accuracy plots)
- **Train and val loss both decrease** and end close to each other.
- **Train and val accuracy rise together** and end around **0.55–0.59**.
- Interpretation: no obvious “train↑ while val↓” pattern; results look more like **limited learning / hard classes** than classic overfitting.

## Test metrics (what they mean)
From your `classification_report`:
- **Accuracy**: **0.594**
- **Macro avg**: precision **0.393**, recall **0.570**, **macro F1 = 0.428**
- **Weighted avg**: precision **0.761**, recall **0.594**, **weighted F1 = 0.647**

How to interpret:
- **Weighted F1** is boosted because the majority class (`nv`) dominates the dataset.
- **Macro F1 (0.428)** is the best single-number “fair across classes” performance summary for this dataset.

## Per-class behavior (the key story)
Notable patterns from your report:
- **`nv`**: precision **0.962**, recall **0.630**
  - The model is **very precise when predicting `nv`** (few false `nv`),
  - but **misses many true `nv`** (often predicted as other classes), consistent with down-weighting `nv`.
- **`df`**: precision **0.060**, recall **0.529**
  - The model is likely **over-predicting `df`** (many false positives), consistent with very high class weight + tiny support.
- **`vasc`**: precision **0.360**, recall **0.818**
  - High recall but moderate precision: again consistent with “rare-class recall boost” behavior.

## Confusion matrix (main confusions to discuss)
Largest/most important confusions visible in your matrix:
- True **`nv` → `mel`** (127) and **`nv` → `df`** (99) and **`nv` → `bkl`** (74)
  - Interpretation: the model often “upgrades” benign `nv` into other classes due to class-weight pressure.
- True **`mel`** is confused with **`bkl`** (31), **`akiec`** (21), and **`nv`** (14)
  - Interpretation: melanoma shares visual patterns with multiple classes; it’s one of the hardest targets.

## Calibration (confidence reliability)
- **ECE**: **0.036239729749307746** (lower is better; this is **pretty good**).
- Interpretation: predicted confidences are generally **reasonably aligned** with empirical accuracy on the test set.

## Grad-CAM sanity check (qualitative)
- In your example (true=`nv`, pred=`bkl` at 0.56), Grad-CAM focused on the **lesion region**.
- Interpretation: the model is “looking in the right place,” and the error is consistent with **look-alike classes** rather than pure noise.

## Important credibility note (for portfolio-quality analysis)
- HAM10000 has multiple images per **`lesion_id`**.
- If you split by image (current approach), the same lesion can appear in train and test (**data leakage**), inflating performance.
- Best practice: use a **group split by `lesion_id`** (keeps lesions separated across splits).

## High-impact next improvements (easy to justify)
- **Fix leakage**: group split on `lesion_id`.
- **Reduce `df` false positives**:
  - cap class weights (e.g., maximum weight 5–6), or
  - switch to **focal loss**, or
  - use balanced sampling instead of extreme weights.
- **Improve `mel`**:
  - targeted augmentation for dermoscopy artifacts (hair/illumination),
  - optionally higher resolution if compute allows,
  - compare the other custom CNNs as an ablation (baseline vs depthwise vs resnetish).


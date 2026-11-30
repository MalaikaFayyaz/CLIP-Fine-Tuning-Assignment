# CLIP Fine-Tuning: Full Fine-Tuning vs LoRA on Flickr8k

## 1. Introduction
This report evaluates pretrained CLIP ViT-B/32 on image text retrieval and fine-tunes it with a manually implemented symmetric contrastive loss using two strategies: full fine-tuning of all weights and LoRA adapters on the attention query and value projections of both encoders.

## 2. CLIP and contrastive learning
CLIP has an image encoder (Vision Transformer) and a text encoder (Transformer). Each output is projected to a shared 512 dimensional space and L2 normalised, so the dot product is cosine similarity. Ranking several captions for one image means sorting them by this similarity.

For a batch of N aligned pairs the scaled similarity matrix S = I T^T / tau has positives on its diagonal and in batch negatives elsewhere. The loss averages a row wise cross entropy (image to text) and a column wise cross entropy (text to image) with targets 0..N-1. Minimising it raises positive similarities and lowers negative ones, with the strongest push on hard negatives. Misaligned rows would make the targets wrong and the model would learn noise.

## 3. Dataset and preprocessing
Flickr8k was loaded from Google Drive. Each image has five captions; one caption per image was sampled with seed 42 after sorting, giving a reproducible pair table. Splits are 70/15/15 and image disjoint (verified by assertion). Only the training split was subsampled. Images and text were processed with the official CLIPProcessor (resize, centre crop to 224, CLIP mean/std normalisation, tokenisation with padding and truncation to 77 tokens).

| Setting | Value |
|---|---|
| Model | openai/clip-vit-base-patch32 |
| Dataset | Flickr8k (one caption per image, seed 42) |
| Pairs after cleaning | 1453 |
| Train / Val / Test | 1000 / 218 / 218 |
| Batch size | 16 |
| Epochs | 3 |
| LR full / LoRA | 1e-05 / 0.0001 |
| Weight decay | 0.01 |
| Temperature | 0.07 |
| LoRA | r=8, alpha=16, dropout=0.1, targets q_proj and v_proj (both branches) |
| GPU | Tesla T4 |
| Versions | torch 2.14.1+cu130, transformers 5.22.1, peft 0.21.2 |

## 4. Methods
**Manual loss.** Features from get_image_features / get_text_features, L2 normalisation, logits = I T^T / 0.07, labels = arange(N), loss = (CE(logits) + CE(logits^T)) / 2. Checked against an explicit log-softmax implementation. CLIP's built-in loss was not used.

**Full fine-tuning.** All parameters trainable, AdamW, gradient clipping at 1.0.

**LoRA.** PEFT LoRA on q_proj and v_proj in all 24 attention blocks (12 vision, 12 text). The code asserts that trainable LoRA tensors exist in both branches, that no base weight is trainable and that a probed base weight is unchanged after training. Both methods used the same pairs, splits, batch order, batch size, epochs and loss.

## 5. Results (held-out test set)

| Metric                           | Original CLIP   | Full Fine-Tuning   | LoRA        |
|:---------------------------------|:----------------|:-------------------|:------------|
| Training loss (final epoch)      | —               | 0.0335             | 0.2063      |
| Validation loss (final epoch)    | 1.1877          | 0.1825             | 0.2179      |
| Test loss                        | 1.1936          | 0.1842             | 0.1985      |
| Image-to-text R@1 (%)            | 70.64           | 70.18              | 81.65       |
| Image-to-text R@5 (%)            | 94.50           | 94.04              | 97.71       |
| Image-to-text R@10 (%)           | 99.08           | 97.71              | 99.08       |
| Text-to-image R@1 (%)            | 67.43           | 72.02              | 80.28       |
| Text-to-image R@5 (%)            | 93.58           | 94.95              | 97.25       |
| Text-to-image R@10 (%)           | 96.33           | 97.71              | 98.62       |
| Total parameters                 | 151,277,313     | 151,277,313        | 151,768,833 |
| Trainable parameters             | 0               | 151,277,313        | 491,520     |
| Trainable percentage (%)         | 0               | 100.00             | 0.3239      |
| Training time (seconds)          | —               | 65.4               | 74.5        |
| Peak GPU memory in training (GB) | —               | 3.67               | 3.16        |
| Checkpoint size (MB)             | —               | 580.6              | 5.37        |

![Training loss](../results/plots/train_loss_comparison.png)

![Validation loss](../results/plots/val_loss_comparison.png)

![Retrieval](../results/plots/retrieval_comparison.png)

![Resources](../results/plots/resources_comparison.png)

## 6. Observations from the measured results

* Image-to-text R@1: baseline 70.64%, full FT 70.18% (-0.46 pts), LoRA 81.65% (+11.01 pts).
* Image-to-text R@5: baseline 94.50%, full FT 94.04% (-0.46 pts), LoRA 97.71% (+3.21 pts).
* Text-to-image R@1: baseline 67.43%, full FT 72.02% (+4.59 pts), LoRA 80.28% (+12.84 pts).
* Text-to-image R@5: baseline 93.58%, full FT 94.95% (+1.38 pts), LoRA 97.25% (+3.67 pts).
* Best mean recall over the four metrics: LoRA.
* Test loss: baseline 1.1936, full FT 0.1842, LoRA 0.1985.
* LoRA trains 491,520 parameters versus 151,277,313 for full FT, 308x fewer (0.324% of the model).
* Checkpoint: 5.37 MB for LoRA versus 580.6 MB for full FT (108x smaller).
* Training time: full FT 65 s, LoRA 75 s (-13.9% saving for LoRA).
* Peak training GPU memory: full FT 3.67 GB, LoRA 3.16 GB.
* Full FT: final train/val gap +0.1490; validation loss not decreasing across epochs.
* LoRA: final train/val gap +0.0115; validation loss decreasing across epochs.

## 7. Discussion
Full fine-tuning updates every weight and can adapt most strongly but risks overfitting a 1,000 pair subset. LoRA restricts the update to a low rank subspace, which regularises training and preserves pretrained knowledge, while training a tiny fraction of the parameters and producing a checkpoint that is orders of magnitude smaller. Time and memory savings are smaller than the parameter ratio because the full network still runs forward and backward; LoRA mainly removes the optimizer state and weight gradients of the frozen weights.

## 8. Limitations and future work
Single seed, three epochs, small training subset, batch size 16 (few in batch negatives) and the one caption test protocol. Future work: full training split, multiple seeds, larger batches, a learnable temperature, LoRA on k_proj, out_proj and MLP layers and the standard five caption evaluation.

## 9. Reproducibility
Seed 42 for Python, NumPy and PyTorch; seeded DataLoader generator recreated for each run; selected pairs and splits saved as CSV in results/. Checkpoints: (add Google Drive share link here).
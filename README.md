# CLIP Fine-Tuning on Flickr8k: Full Fine-Tuning vs LoRA

Compares pretrained CLIP ViT-B/32, full fine-tuning and LoRA fine-tuning for image text retrieval on Flickr8k using a manually implemented symmetric contrastive loss.

## Key results (test set, one caption per image)

| Model | I→T R@1 | I→T R@5 | T→I R@1 | T→I R@5 | Trainable params | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|
| Original CLIP | 70.64 | 94.50 | 67.43 | 93.58 | 0 | n/a |
| Full FT | 70.18 | 94.04 | 72.02 | 94.95 | 151,277,313 | 580.6 MB |
| LoRA | 81.65 | 97.71 | 80.28 | 97.25 | 491,520 | 5.37 MB |

Full table: `results/comparison.csv`. Report: `reports/report.pdf`.

## Repository structure

```text
README.md
CLIP_Full_vs_LoRA.ipynb   # complete notebook
reports/report.pdf        # technical report
results/comparison.csv    # all metrics
results/plots/            # loss, retrieval and resource plots
results/split_*.csv       # exact train/val/test pairs
```

## How to reproduce

1. Upload Flickr8k to Google Drive at `MyDrive/Dataset` (Kaggle layout `Images/` + `captions.txt`, the original `Flicker8k_Dataset/` + `Flickr8k.token.txt`, or a zip of either).
2. Open `CLIP_Full_vs_LoRA.ipynb` in Google Colab with a T4 GPU.
3. Run all cells. The notebook mounts Drive, copies the dataset locally, selects one caption per image with seed 42, builds 70/15/15 image disjoint splits, evaluates the baseline, trains both methods and writes results to `MyDrive/CLIP_Assignment`.

## Configuration

Model `openai/clip-vit-base-patch32`, batch size 16, 3 epochs, AdamW (lr 1e-05 full / 0.0001 LoRA, weight decay 0.01), temperature 0.07, 1000 training pairs, LoRA r=8 alpha=16 dropout=0.1 on q_proj and v_proj in both encoders.

## Requirements

`torch transformers peft accelerate scikit-learn matplotlib pandas pillow tqdm`

## Checkpoints

Checkpoints are stored on Google Drive (too large for GitHub): [checkpoints](https://drive.google.com/drive/folders/1vmCss9YR3fMbh-XmQulT8W7XsmP3X4N1?usp=drive_link)

* `checkpoints/full_finetuned/`: full fine-tuned CLIP (`CLIPModel.from_pretrained`)
* `checkpoints/clip_lora/`: LoRA adapter (`PeftModel.from_pretrained(CLIPModel.from_pretrained(base), path)`)

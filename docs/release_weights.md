# Publishing Model Weights to GitHub Releases

Training checkpoints (`best.pth` / `last.pth`) include optimizer, scheduler, and `GradScaler` states, making them unnecessarily large for distribution and unsuitable for direct Git commits. Instead, publish lightweight inference weights via **GitHub Releases**.

## Step 1: Export Lightweight Release Weights

Use `scripts/export_release.py` to strip optimizer/scheduler states, retain only `model_state_dict` and essential metadata, and generate a `.sha256` checksum file:

```bash
uv run scripts/export_release.py \
  --checkpoint outputs/etnet_drive/checkpoints/best.pth \
  --output dist/etnet-drive-v0.2.0.pth

uv run scripts/export_release.py \
  --checkpoint outputs/etnet_chasedb1/checkpoints/best.pth \
  --output dist/etnet-chasedb1-v0.2.0.pth
```

This creates the following files under `dist/` (which is git-ignored):
- `etnet-drive-v0.2.0.pth`
- `etnet-drive-v0.2.0.pth.sha256`

## Step 2: Create and Push a Git Tag

```bash
git tag -a v0.2.0 -m "Release v0.2.0: Refactored ET-Net with pretrained weights"
git push origin v0.2.0
```

## Step 3: Upload to GitHub Releases

### Option A: Using GitHub CLI (`gh`, recommended)

1. Install [GitHub CLI](https://cli.github.com/) and authenticate:
   ```bash
   gh auth login
   ```
2. Create the release and upload the weight files and checksums:
   ```bash
   gh release create v0.2.0 \
     dist/etnet-drive-v0.2.0.pth \
     dist/etnet-drive-v0.2.0.pth.sha256 \
     dist/etnet-chasedb1-v0.2.0.pth \
     dist/etnet-chasedb1-v0.2.0.pth.sha256 \
     --title "ET-Net v0.2.0 Pretrained Weights" \
     --notes "PyTorch GPU reproduction weights for DRIVE and CHASE-DB1."
   ```

### Option B: Using the GitHub Web UI

1. Open your repository on GitHub and click **Releases** -> **Draft a new release**.
2. Under **Choose a tag**, select `v0.2.0`.
3. Fill in the release title and notes (include your evaluation metrics table for `AUC`, `Dice`, and `mIoU`).
4. Drag and drop the `.pth` and `.sha256` files from `dist/` into **Attach binaries by dropping them here or selecting them**.
5. Click **Publish release**.

## Step 4: Verify and Use Downloaded Weights

Users can verify the checksum and run evaluation directly:

```powershell
# Verify SHA-256 on Windows PowerShell
Get-FileHash etnet-drive-v0.2.0.pth -Algorithm SHA256

# Run evaluation
uv run eval.py --config configs/drive.yaml --checkpoint etnet-drive-v0.2.0.pth --split val
```

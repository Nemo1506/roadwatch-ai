# Running Optional PyTorch Backends (RF-DETR / SegFormer / ResNet50) on Google Colab or Linux

Local Windows machines with strict Application Control policies may block `torch._C`.
Use Google Colab (free T4 GPU) or any Linux Docker host to enable neural embeddings and
custom detectors cleanly:

```bash
pip install torch torchvision transformers rfdetr
export ROADWATCH_VISION_BACKEND=torch
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Integrating a Trained Checkpoint
1. Store your checkpoint path in an env var (never hardcode personal disk paths).
2. Load checkpoints with PyTorch's default `weights_only=True` whenever possible.
3. Plug your detector output (`bbox`, `confidence`, `label`) into `app/services/vision.py`.
4. `app/services/embeddings.py` already includes `ResNet50Embedder` (2048-D L2-normalized),
   matching `database/postgis_pgvector.sql` (`embedding vector(2048)`).
5. Always benchmark Precision, Recall, and F1 on a held-out labeled dataset before citing
   accuracy or false-positive reduction metrics.

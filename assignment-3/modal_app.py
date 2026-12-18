"""GPU experiments for CS156 Assignment 3, run on Modal.

    modal run --detach modal_app.py --experiment probe
    modal run --detach modal_app.py --experiment finetune --epochs 10
    modal run --detach modal_app.py --experiment ablation --epochs 10

Tail a run with `modal app logs <app-id>`. Every run also appends its log to
/ICW/logs/<experiment>-<timestamp>.log on the Modal volume for the record.
"""
import json
import time
from pathlib import Path

import modal

app = modal.App("cs156-icw")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "torchvision", "numpy", "scikit-learn", "pillow")
)
volume = modal.Volume.from_name("cs156-icw", create_if_missing=True)

DATA = Path("/data/ICW")       # mounted volume
LOCAL = Path("/tmp/ICW")       # container-local copy, random access is much faster
LOG_DIR = DATA / "logs"

# numeric constants
SIDE = 224
BATCH = 64
LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
PROBE_LR = 1e-3
PROBE_EPOCHS = 300


def log(line, handle=None):
    """Print for `modal app logs`, and mirror into the run's log file."""
    stamp = time.strftime("%H:%M:%S")
    print(f"{stamp} {line}", flush=True)
    if handle is not None:
        handle.write(f"{stamp} {line}\n")
        handle.flush()


def open_log(name):
    """Append to a per-run log on the volume and return its handle."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.log"
    return path.open("a"), path


def load_pixels():
    """Container-local copy of the uint8 pixel cache, then memory-map it."""
    import shutil

    import numpy as np

    LOCAL.mkdir(parents=True, exist_ok=True)
    cache = LOCAL / "padded_224_u8.npy"
    if not cache.exists():   # 12.5 GB, streamed once per container
        with open(DATA / "padded_224_u8.npy", "rb") as src, open(cache, "wb") as dst:
            shutil.copyfileobj(src, dst, 64 * 2**20)
    return np.load(cache, mmap_mode="r"), dict(np.load(DATA / "padded_224_meta.npz"))


def pooled_split(ids, seed=0):
    """Everything in one pool: split each identity's images 75/25."""
    import numpy as np

    rng = np.random.default_rng(seed)
    by_id = {}
    for i, cat in enumerate(ids):
        by_id.setdefault(cat, []).append(i)
    train_idx, test_idx = [], []
    for g in by_id.values():
        rng.shuffle(g)
        cut = max(1, int(0.75 * len(g)))
        train_idx += g[:cut]
        test_idx += g[cut:]
    return by_id, np.array(train_idx), np.array(test_idx)


@app.function(image=image, gpu="A10G", volumes={"/data": volume}, timeout=4 * 60 * 60, memory=32768)
def probe(embeddings="resnet50_layer4_embeddings.npz"):
    """Linear probe over every identity in the pool (closed-set protocol).

    `embeddings` names the file on the volume. The default cache holds the FROZEN
    ResNet50 features only - probing a fine-tuned backbone needs its own export,
    or the probe would silently train on stale features.
    """
    import numpy as np
    import torch
    from torch import nn

    handle, path = open_log("probe")
    log(f"probe started, log {path}", handle)

    emb = np.load(DATA / embeddings)
    X, ids = emb["x"], emb["identity"]
    log(f"embeddings {embeddings} · {X.shape}", handle)
    by_id, train_idx, test_idx = pooled_split(ids)
    log(f"identities {len(by_id)} · train {len(train_idx)} · test {len(test_idx)}", handle)

    classes = sorted(by_id)
    label = {cat: i for i, cat in enumerate(classes)}
    device = "cuda"
    Xt = torch.tensor(X, device=device)
    yt = torch.tensor([label[c] for c in ids], device=device)
    head = nn.Linear(X.shape[1], len(classes)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=PROBE_LR)
    tr = torch.tensor(train_idx, device=device)
    te = torch.tensor(test_idx, device=device)

    for epoch in range(PROBE_EPOCHS):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(head(Xt[tr]), yt[tr])
        loss.backward()
        opt.step()
        with torch.no_grad():
            acc = (head(Xt[te]).argmax(1) == yt[te]).float().mean().item()
        if epoch % 5 == 0 or epoch == PROBE_EPOCHS - 1:
            log(f"epoch {epoch + 1}: train loss {loss.item():.4f} · test acc {acc:.4f}", handle)

    log(f"final probe acc {acc:.4f} · chance {1 / len(classes):.4f}", handle)
    volume.commit()
    handle.close()


@app.function(image=image, gpu="A10G", volumes={"/data": volume}, timeout=4 * 60 * 60, memory=32768)
def finetune(epochs=5, reset_layer4=False, seed=0):
    """Train layer4 + a linear head on the pooled closed-set split."""
    import numpy as np
    import torch
    from torch import nn
    from torchvision.models import ResNet50_Weights, resnet50

    tag = "random" if reset_layer4 else "pretrained"
    handle, path = open_log(f"finetune-{tag}")
    log(f"finetune ({tag} layer4) started, log {path}", handle)

    pixels, meta = load_pixels()
    by_id, train_idx, test_idx = pooled_split(meta["identity"], seed=seed)
    classes = sorted(by_id)
    label = {cat: i for i, cat in enumerate(classes)}
    y_train = torch.tensor([label[c] for c in meta["identity"][train_idx]])
    y_test = torch.tensor([label[c] for c in meta["identity"][test_idx]])
    log(f"identities {len(classes)} · train {len(train_idx)} · test {len(test_idx)}", handle)

    torch.manual_seed(seed)
    device = "cuda"
    model = resnet50(weights=ResNet50_Weights.DEFAULT).eval().to(device)
    model.fc = nn.Identity()
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("layer4")
    model.layer4.train()   # layer4 BatchNorm adapts; layer1-3 stay frozen in eval()
    if reset_layer4:
        for block in model.layer4.children():
            for sub in block.modules():
                if hasattr(sub, "reset_parameters"):
                    sub.reset_parameters()

    head = nn.Linear(2048, len(classes)).to(device)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": LR_BACKBONE},
        {"params": head.parameters(), "lr": LR_HEAD},
    ])
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    def batches(idx, y, shuffle=True):
        order = np.random.permutation(len(idx)) if shuffle else np.arange(len(idx))
        for s in range(0, len(idx), BATCH):
            b = order[s:s + BATCH]
            x = torch.from_numpy(np.asarray(pixels[idx[b]])).permute(0, 3, 1, 2).float().to(device) / 255
            yield (x - mean) / std, y[b].to(device)

    @torch.no_grad()
    def accuracy():
        model.eval()       # score with the statistics as they stand
        hits = [(head(model(x)).argmax(1) == y) for x, y in batches(test_idx, y_test, shuffle=False)]
        model.layer4.train()
        return torch.cat(hits).float().mean().item()

    # preemption restarts the container from scratch, so pick up where the last
    # periodic checkpoint left off instead of retraining from epoch 0
    resume = max((DATA / "checkpoints").glob(f"finetune-{tag}-e*.pt"),
                 key=lambda q: int(q.stem.split("-e")[-1]), default=None)
    start = 0
    if resume is not None:
        saved = torch.load(resume, map_location=device, weights_only=False)
        model.layer4.load_state_dict(saved["layer4"])
        head.load_state_dict(saved["head"])
        start = int(resume.stem.split("-e")[-1])
        log(f"resumed {resume.name} at epoch {start}", handle)
    log(f"epoch {start}: test acc {accuracy():.4f}", handle)
    for epoch in range(start, epochs):
        for xb, yb in batches(train_idx, y_train):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(head(model(xb)), yb)
            loss.backward()
            opt.step()
        acc = accuracy()
        log(f"epoch {epoch + 1}: loss {loss.item():.4f} · test acc {acc:.4f}", handle)
        if (epoch + 1) % 20 == 0:   # periodic checkpoints to benchmark later networks
            ckpt = DATA / "checkpoints" / f"finetune-{tag}-e{epoch + 1:03d}.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"layer4": model.layer4.state_dict(), "head": head.state_dict(),
                        "classes": classes, "test_acc": acc}, ckpt)
            log(f"saved {ckpt}", handle)

    final = accuracy()
    ckpt = DATA / "checkpoints" / f"finetune-{tag}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"layer4": model.layer4.state_dict(), "head": head.state_dict(),
                "classes": classes, "test_acc": final}, ckpt)
    log(f"saved {ckpt} · final test acc {final:.4f}", handle)
    volume.commit()
    handle.close()
    return final


@app.local_entrypoint()
def main(experiment: str = "probe", epochs: int = 5, seed: int = 0, reset: bool = False):
    if experiment == "probe":
        # frozen ResNet50 features; a fine-tuned probe needs a fresh embeddings export
        probe.remote()
    elif experiment == "finetune":
        finetune.remote(epochs=epochs, reset_layer4=reset, seed=seed)
    elif experiment == "ablation":
        # one container, both conditions: in detached mode only the last-triggered
        # function stays alive, so a parallel starmap can silently lose a job
        for reset in (False, True):
            finetune.remote(epochs=epochs, reset_layer4=reset, seed=seed)
    else:
        raise SystemExit(f"unknown experiment {experiment!r}")

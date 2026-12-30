"""Warm-start ML-1M models from the active, trusted WebSim bundles.
Run with PYTHONPATH pointing at WebSim and the dataset and output as arguments.
The target directory must be separate from artifacts. Only the winner is written.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from dataset_utils import load_user_sequences
from bert4rec import BERT4Rec
from gru4rec import GRU4Rec
from sasrec import SASRec
from lightgcn import LightGCN
from bprmf import BPRMF
from multvae import MultiVAE

PLAN = dict(
    bert4rec=(100, 0.00018),
    gru4rec=(100, 0.00016),
    sasrec=(100, 0.0006),
    bprmf=(250, 0.001),
    lightgcn=(200, 0.001),
    multvae=(100, 0.0004),
)
D = "cuda"


def stats(ranks):
    r = torch.cat(ranks).cpu().double()
    out = {}
    for k in (10, 20):
        out["HR@" + str(k)] = (r <= k).double().mean().item()
        out["NDCG@" + str(k)] = ((r <= k) / torch.log2(1 + r)).mean().item()
    return out


def fit(name, raw, source, out, sas_full=False):
    torch.manual_seed(430)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    epochs, lr = PLAN[name]
    if sas_full:
        assert name == "sasrec"
        lr = 0.0015
    file = source / (name + "_ml1m.pt")
    old = torch.load(file, map_location="cpu", weights_only=False)
    cfg = old["config"]
    mapping = old["item2idx"]
    state = old["model_state_dict"]
    U, N = len(raw), len(mapping)
    assert (U, N) == (6034, 3533)
    data = [
        [mapping[j] for j in raw[i]]
        for i in sorted(raw, key=str if name == "bprmf" else int)
    ]
    hist = [s[:-2] for s in data]
    valid, test = [torch.tensor([s[i] for s in data], device=D) for i in (-2, -1)]
    assert all(s[-2] not in s[:-2] and s[-1] not in s[:-2] for s in data)
    is_bert = name == "bert4rec"
    graph = name == "lightgcn"
    matrix = name in ("bprmf", "lightgcn")
    vae = name == "multvae"
    L = cfg.get("max_len", cfg.get("max_history"))
    seq = torch.tensor([([0] * (L + 1) + s)[-L - 1 :] for s in hist], device=D)
    recent = seq[:, 1:].contiguous()
    rows = torch.tensor([i for i, h in enumerate(hist) for _ in h], device=D)
    cols = torch.tensor([x for h in hist for x in h], device=D)
    full = torch.zeros((U, N + 1), dtype=torch.bool, device=D)
    full[rows, cols] = True
    seen = full
    if vae or name == "bprmf":
        seen = torch.zeros_like(full)
        seen.scatter_(1, recent, True)
        seen[:, 0] = False
    c = {k: v for k, v in cfg.items() if k not in ("mask_prob", "max_history")}
    if name == "gru4rec":
        c.pop("max_len")
    if vae:
        net = MultiVAE(N + 1, [cfg["hidden_dim"], cfg["latent_dim"]], cfg["dropout"])
    elif graph:
        net = LightGCN(norm_adj=state["norm_adj"], **c)
    else:
        net = dict(bert4rec=BERT4Rec, gru4rec=GRU4Rec, sasrec=SASRec, bprmf=BPRMF)[
            name
        ](**c)
    net.load_state_dict(state)
    net.to(D)
    if matrix:
        lens = full.sum(1)
        offsets = lens.cumsum(0) - lens

    def bert_hidden(x):
        # The vocabulary projection is only needed at masked positions.
        h = net.dropout(
            net.item_embedding(x) + net.position_embedding(torch.arange(L, device=D))
        )
        return net.layer_norm(net.transformer(h, src_key_padding_mask=x.eq(0)))

    @torch.no_grad()
    def evaluate(target):
        net.eval()
        ranks = []
        if graph:
            users, items = net.computer()
        for i in range(0, U, 256):
            sl = slice(i, i + 256)
            x = recent[sl]
            if is_bert:
                masked = F.pad(x[:, 1:], (0, 1), value=N + 1)
                scores = net.output(bert_hidden(masked)[:, -1])[:, : N + 1]
            elif name == "gru4rec":
                scores = net.output(net.gru(net.item_embedding(x))[0][:, -1])
            elif name == "sasrec":
                scores = net.predict_scores(x)
            elif graph:
                scores = users[i + 1 : i + 1 + len(x)] @ items.T
            elif vae:
                scores = net.recommend_logits(seen[sl].float())
            else:
                scores = (
                    net.item_embedding(x).sum(1) / x.ne(0).sum(1, keepdim=True)
                ) @ net.item_embedding.weight.T
            scores[:, 0] = -1e9
            scores.masked_fill_(seen[sl], -1e9)
            truth = scores.gather(1, target[sl, None])
            rank = (scores > truth).sum(1) + 1
            ranks.append(torch.where(torch.isfinite(truth[:, 0]), rank, 0))
        assert torch.cat(ranks).min().item() > 0
        return stats(ranks)

    base = evaluate(valid)
    print(name, "base", base, "recorded", old["best_valid_hr"], flush=True)
    assert abs(base["HR@10"] - old["best_valid_hr"]) < 1e-6

    def key(v):
        return v["HR@10"], v["NDCG@10"]

    winner = base
    best_step = 0
    weights = state
    best_items = None
    history = []
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for e in range(1, epochs + 1):
        net.train()
        losses = []
        if matrix:
            n = 60000 if graph else 80000
            uid = torch.randint(U, (n,), device=D)
            pos = cols[offsets[uid] + (torch.rand(n, device=D) * lens[uid]).long()]
            neg = torch.randint(1, N + 1, (n,), device=D)
            bad = full[uid, neg]
            while bad.any():
                neg[bad] = torch.randint(1, N + 1, (int(bad.sum()),), device=D)
                bad = full[uid, neg]
            opt.zero_grad(set_to_none=True)
            bpr, reg = net.bpr_loss(uid + 1, pos, neg)
            loss = bpr + 1e-4 * reg
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        else:
            for ids in torch.randperm(U, device=D).split(128 if sas_full else 256):
                opt.zero_grad(set_to_none=True)
                x = seq[ids, :-1]
                y = recent[ids]
                if is_bert:
                    mask = (torch.rand(y.shape, device=D) < cfg["mask_prob"]) & y.ne(0)
                    mask[:, -1] |= ~mask.any(dim=1)
                    h = bert_hidden(y.masked_fill(mask, N + 1))
                    loss = F.cross_entropy(net.output(h[mask]), y[mask])
                elif name == "gru4rec":
                    h = net.dropout(net.gru(net.item_embedding(x))[0])
                    use = x.ne(0)
                    loss = F.cross_entropy(net.output(h[use]), y[use])
                elif sas_full:
                    use = x.ne(0)
                    features = net(x)[use]
                    logits = features @ net.item_embedding.weight[1:].T
                    loss = F.cross_entropy(logits / 2.0, y[use] - 1)
                elif name == "sasrec":
                    neg = torch.randint(1, N + 1, x.shape, device=D)
                    bad = full[ids[:, None], neg]
                    while bad.any():
                        neg[bad] = torch.randint(1, N + 1, (int(bad.sum()),), device=D)
                        bad = full[ids[:, None], neg]
                    loss = net.calculate_loss(x, y.masked_fill(x.eq(0), 0), neg)
                else:
                    batch = full[ids].float()
                    logits, mu, logvar = net(batch)
                    loss = net.loss_fn(logits, batch, mu, logvar, 0.2)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
        loss_value = torch.stack(losses).mean().item()
        assert math.isfinite(loss_value)
        v = evaluate(valid)
        history.append(dict(epoch=old["best_epoch"] + e, loss=loss_value, **v))
        if key(v) > key(winner):
            best_step = e
            winner = v
            weights = {
                k: t.detach().cpu().clone() if k != "norm_adj" else state[k]
                for k, t in net.state_dict().items()
            }
            if matrix:
                with torch.no_grad():
                    best_items = (
                        (net.computer()[1] if graph else net.item_embedding.weight)
                        .detach()
                        .cpu()
                        .clone()
                    )
        if e == 1 or e % 10 == 0:
            print(
                f"{name} {e}/{epochs} valid={v['HR@10']:.6f} best={winner['HR@10']:.6f} at +{best_step} time={time.monotonic()-start:.1f}s peak={torch.cuda.max_memory_reserved()//1048576}MiB",
                flush=True,
            )
    net.load_state_dict(weights)
    assert key(evaluate(valid)) == key(winner)
    final = evaluate(test)
    record = dict(
        model=name,
        sas_full=sas_full,
        base_epoch=old["best_epoch"],
        base_valid=base,
        base_test=old["test_metrics"],
        epochs=epochs,
        lr=lr,
        best_extra=best_step,
        best_epoch=old["best_epoch"] + best_step,
        valid=winner,
        test=final,
        source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        valid_history=history,
    )
    dest = out / file.name
    if best_step:
        prev = [
            {k: float(v) if k != "epoch" else int(v) for k, v in r.items()}
            for r in old["valid_history"][: old["best_epoch"]]
        ]
        bundle = dict(
            old,
            model_state_dict=weights,
            best_epoch=record["best_epoch"],
            best_valid_hr=winner["HR@10"],
            valid_history=prev + history,
            test_metrics=final,
            continued_from=old["best_epoch"],
        )
        if matrix:
            bundle["final_item_embeddings"] = best_items
        torch.save(bundle, dest.with_suffix(".tmp"))
    else:
        shutil.copyfile(file, dest.with_suffix(".tmp"))
    dest.with_suffix(".tmp").replace(dest)
    record["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (out / (name + ".json")).write_text(json.dumps(record, indent=2))
    print(name, "DONE", best_step, final, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("artifacts"))
    p.add_argument("--models", nargs="+", choices=list(PLAN), default=list(PLAN))
    p.add_argument(
        "--sas-full",
        action="store_true",
        help="Continue SASRec with a full-catalog next-item loss.",
    )
    p.add_argument(
        "--epochs", type=int, help="Override the additional epochs per model."
    )
    a = p.parse_args()
    if a.epochs is not None:
        if a.epochs <= 0:
            p.error("Positive --epochs required")
        for model in a.models:
            PLAN[model] = (a.epochs, PLAN[model][1])
    if a.sas_full and a.models != ["sasrec"]:
        p.error("--sas-full requires --models sasrec")
    if a.source.resolve() == a.out.resolve():
        p.error("Use a separate output directory")
    if not torch.cuda.is_available():
        p.error("This continuation driver requires a CUDA GPU")
    a.out.mkdir(exist_ok=True, parents=True)
    torch.cuda.set_per_process_memory_fraction(0.075)
    print(
        "GPU",
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch.cuda.get_device_name(),
        torch.__version__,
        flush=True,
    )
    raw = load_user_sequences(a.dataset)
    for name in a.models:
        fit(name, raw, a.source, a.out, a.sas_full)
        gc.collect()
        torch.cuda.empty_cache()

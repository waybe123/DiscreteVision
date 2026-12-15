import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import psutil
import torch as t
from PIL import Image
from skimage.metrics import structural_similarity
from sklearn.datasets import load_digits
from torch import nn

t.set_num_threads(3)


def save(img, name="view.png"):
    Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8")).save(name)


def timing(fn):
    with t.no_grad():
        fn()
        if t.cuda.is_available():
            t.cuda.synchronize()
        start = time.perf_counter()
        for i in range(10):
            fn()
        if t.cuda.is_available():
            t.cuda.synchronize()
        return round((time.perf_counter() - start) * 100, 4)


def devices():
    return ["cpu"] + (["cuda"] if t.cuda.is_available() else [])


history = []


def record(value):
    history.append(float(value))


def run(**params) -> dict:
    history.clear()
    t.manual_seed(44)
    np.random.seed(44)
    if t.cuda.is_available():
        t.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    data = experiment(**params)
    mem = psutil.Process().memory_info()
    data.update(
        seconds=round(time.perf_counter() - start, 3),
        peak_RAM_MiB=round(getattr(mem, "peak_wset", mem.rss) / 2**20, 2),
        GPU=t.cuda.get_device_name() if t.cuda.is_available() else "CPU",
        peak_allocated_MiB=round(t.cuda.max_memory_allocated() / 2**20, 2),
        curve=history.copy(),
    )
    Path("report.json").write_text(json.dumps(data, indent=2, default=float))
    return data


busy = threading.Lock()
error = ""


def launch(port: int = 8765):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                self.reply(
                    Path(__file__).with_name("index.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif p == "/state":
                self.reply(
                    json.dumps(
                        dict(
                            busy=busy.locked(),
                            error=error,
                            curve=history,
                            config=defaults,
                        )
                    ).encode()
                )
            elif p[1:] in ["report.json", "view.png"] and Path(p[1:]).is_file():
                self.reply(
                    Path(p[1:]).read_bytes(),
                    "image/png" if p.endswith("png") else "application/json",
                )
            else:
                self.send_error(404)

        def do_POST(self):
            if (
                self.headers.get("Origin") != f"http://127.0.0.1:{port}"
                or self.path != "/run"
                or not busy.acquire(False)
            ):
                return self.send_error(403)

            def job(raw):
                global error
                try:
                    error = ""
                    params = json.loads(raw)
                    assert set(params) == set(defaults)
                    run(**params)
                except Exception as e:
                    error = str(e)
                finally:
                    busy.release()

            threading.Thread(
                target=job,
                args=(self.rfile.read(min(2048, int(self.headers["Content-Length"]))),),
                daemon=True,
            ).start()
            self.reply(b"{}")

    print(f"http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["gui", "benchmark", *actions])
    parser.add_argument("--config", default="{}", help="JSON keyword arguments")
    a = parser.parse_args()
    print(dict(gui=launch, benchmark=run, **actions)[a.command](**json.loads(a.config)))


def inspect():
    return json.loads(Path("report.json").read_text())


defaults = dict(steps=300, codes=32, temperature=0.85)


class VQ(nn.Module):
    def __init__(self, k, s):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, s, s), nn.ReLU(), nn.Conv2d(32, 8, 1)
        )
        self.book = nn.Embedding(k, 8)
        self.book.weight.data.mul_(0.15)
        self.decoder = nn.Sequential(
            nn.Conv2d(8, 32, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, s, s),
            nn.Sigmoid(),
        )

    def encode(self, x):
        z = self.encoder(x).movedim(1, -1)
        return z, t.cdist(z.flatten(0, 2), self.book.weight).argmin(1).view(
            z.shape[:-1]
        )

    def decode(self, ids):
        return self.decoder(self.book(ids).movedim(-1, 1))

    def forward(self, x):
        z, ids = self.encode(x)
        q = self.book(ids)
        return self.decoder((z + (q - z).detach()).movedim(-1, 1)), (
            q - z.detach()
        ).square().mean() + 0.25 * (z - q.detach()).square().mean()


class Prior(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.emb = nn.Embedding(k + 1, 32)
        self.rnn = nn.GRU(32, 64, batch_first=True)
        self.out = nn.Linear(64, k)

    def forward(self, x):
        return self.out(self.rnn(self.emb(x))[0])


@t.no_grad()
def sample(prior, k, temperature, top=8):
    seq = t.full((8, 1), k)
    for i in range(16):
        v, j = prior(seq)[:, -1].topk(min(top, k))
        seq = t.cat(
            [seq, j.gather(1, t.multinomial((v / temperature).softmax(-1), 1))], 1
        )
    return seq[:, 1:].reshape(8, 4, 4)


def fit(model, steps, loss):
    opt = t.optim.AdamW(model.parameters(), lr=0.006)
    schedule = t.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(steps):
        value = loss(t.randint(1400, (64,)))
        opt.zero_grad()
        value.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        schedule.step()
        record(value.item())


def experiment(steps=300, codes=32, temperature=0.85):
    assert 4 <= codes <= 256 and 1 <= steps <= 2000 and temperature > 0
    data = t.Tensor(load_digits().images[:, None]) / 16
    test = data[-128:]
    rows = []
    for k, s in [(codes // 2, 2), (codes, 4), (codes, 2)]:
        history.clear()
        model = VQ(k, s)

        def objective(ix):
            y, v = model(data[ix])
            return (y - data[ix]).square().mean() + v

        fit(model, steps, objective)
        ids = model.encode(test)[1]
        y = model.decode(ids).detach()
        p = ids.flatten().bincount(minlength=k) / ids.numel()
        mse = float((y - test).square().mean())
        rows.append(
            dict(
                codes=k,
                length=ids[0].numel(),
                MAE=float((y - test).abs().mean()),
                MSE=mse,
                PSNR=-10 * np.log10(mse),
                SSIM=np.mean(
                    [
                        structural_similarity(a, b, data_range=1)
                        for a, b in zip(y[:, 0].numpy(), test[:, 0].numpy())
                    ]
                ),
                usage=float((p > 0).float().mean()),
                perplexity=float(t.distributions.Categorical(p).entropy().exp()),
            )
        )
    curve = history.copy()
    prior = Prior(k)

    def nll(tokens):
        seq = t.cat([t.full((len(tokens), 1), k), tokens.flatten(1)], 1)
        return nn.functional.cross_entropy(
            prior(seq[:, :-1]).transpose(1, 2), seq[:, 1:]
        )

    train = model.encode(data[:1400])[1]
    fit(prior, steps, lambda ix: nll(train[ix]))
    history[:] = curve
    generated = model.decode(sample(prior, k, temperature)).detach()

    def strip(x):
        return t.cat(list(x[:8, 0]), 1)

    save(t.cat([strip(test), strip(y), strip(generated)]).numpy())
    t.save((k, model.state_dict(), prior.state_dict()), "model.pt")
    ids.byte().numpy().tofile("tokens.bin")
    assert t.equal(y, reconstruct())
    times = {}
    for d in devices():
        model.to(d)
        x = test.to(d)
        times[d] = [timing(lambda: model.encode(x)), timing(lambda: model(x))]
    return dict(
        rows=rows,
        prior_validation_nll=nll(ids).item(),
        tokenize_reconstruct_ms=times,
        bytes=Path("tokens.bin").stat().st_size,
        model_bytes=Path("model.pt").stat().st_size,
        frequency=p.tolist(),
    )


def restore():
    k, a, b = t.load("model.pt", weights_only=True)
    m = VQ(k, 2)
    m.load_state_dict(a)
    prior = Prior(k)
    prior.load_state_dict(b)
    return k, m, prior


def reconstruct():
    ids = t.from_numpy(np.fromfile("tokens.bin", np.uint8)).long().reshape(-1, 4, 4)
    y = restore()[1].decode(ids).detach()
    save(y[0, 0].numpy(), "decoded.png")
    return y


def tokenize(path):
    x = t.Tensor(np.array(Image.open(path).convert("L").resize((8, 8)))) / 255
    restore()[1].encode(x[None, None])[1].byte().numpy().tofile("tokens.bin")


def generate(temperature=0.85):
    k, m, p = restore()
    save(m.decode(sample(p, k, temperature))[0, 0].detach().numpy(), "sample.png")


def check():
    m = VQ(4, 2)
    x = t.rand(3, 1, 8, 8)
    z, ids = m.encode(x)
    assert t.equal(ids, ((z[..., None, :] - m.book.weight) ** 2).sum(-1).argmin(-1))
    m(x)[0].sum().backward()
    assert m.encoder[0].weight.grad.abs().sum() > 0


actions = {
    "train": run,
    "train-prior": run,
    "generate": generate,
    "inspect": inspect,
    "evaluate": inspect,
    "tokenize": tokenize,
    "reconstruct": reconstruct,
}

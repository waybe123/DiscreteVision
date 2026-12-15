# DiscreteVision

Visual vocabulary studio · Local research preview

![Application Screenshot](docs/images/screenshot.png)

## Windows quick start
From the project directory in a Python 3.12 environment

```powershell
python -m pip install .
discretevision benchmark
discretevision gui
```

Open http://127.0.0.1:8765. Use a dedicated working directory. Runs replace demo outputs there. Input fields accept JSON values.

## SDK and commands

`import discretevision as lab` then `lab.run(**lab.defaults)`. Each command accepts keyword arguments via `--config` as a JSON object. Run benchmark first.

- `discretevision train` calls `lab.run(**params) -> dict`
- `discretevision train-prior` calls `lab.run(**params) -> dict`
- `discretevision generate` calls `lab.generate(temperature=0.85)`
- `discretevision inspect` calls `lab.inspect()`
- `discretevision evaluate` calls `lab.inspect()`
- `discretevision tokenize` calls `lab.tokenize(path)`
- `discretevision reconstruct` calls `lab.reconstruct()`

## Experiment and limitations
Uses the first 1400 sklearn digits for fitting and final 128 for evaluation. Pixel size 8 by 8. Byte indices and separate weight file. Causal GRU prior trained on the last tokenizer. No RGB datasets, EMA updates or interactive editing. Latencies per batch of 128.

## Install the preview wheel

    python -m pip install https://raw.githubusercontent.com/waybe123/DiscreteVision/main/dist/discretevision-0.1.0-py3-none-any.whl

## Verification

The included report.json records a local Windows run. Time includes setup and output writing. GPU memory measures peak PyTorch allocations. Training uses CPU. Device comparisons cover inference where available. For core tests install pytest and run python -m pytest tests. For the separate Windows UI test install playwright and Edge, then run python -m pytest smoke_test.py with the package installed and port 8765 free. The GUI runs the bundled experiment and exports its JSON. Detailed workflows use the SDK.


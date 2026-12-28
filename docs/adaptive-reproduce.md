# Reproduce ReliMarkov 3.0

[Protocol commit](https://github.com/Tejas-c-0/ReliMarkov/commit/684bb156009003e94deb4222cf6771d13297898b) · [Code and calibration freeze](https://github.com/Tejas-c-0/ReliMarkov/commit/56e21bf68db25c8dd9990753f4721d55baca8226) · [Results](adaptive-results.md)

## Try the example

From the repository root, install NumPy and pandas and run `python -m relimarkov.adaptive_demo`. On Windows, option 4 in `run_windows.cmd` does this for you. The inputs are invented topics. The weights come from the published calibration table. Nothing is trained or downloaded by the Python example.

## Reproduce the published results

The research scripts reference files in the repository. Use an extracted repository ZIP or an LF checkout. On Windows the following PowerShell setup uses an isolated environment. Match Python 3.12.16 exactly for the locked evaluation. It verifies the environment, source files, protocol and inputs before scoring. The full run needs several GB of free memory.

```powershell
git -c core.autocrlf=false clone https://github.com/Tejas-c-0/ReliMarkov.git
Set-Location ReliMarkov
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install numpy==2.3.5 pandas==2.2.3 pyarrow==25.0.1
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $python -W error -m unittest discover -s tests -v
```

To reproduce the final evaluation only, obtain the following two files from the pinned [KuaiRec mirror](https://huggingface.co/datasets/valeriol29/KuaiRec/tree/dc658a7928af7eec258ab3ba12ee0280513db238). The names below are local aliases. No KuaiRand files are required for this step.

```powershell
New-Item -ItemType Directory -Force data/kuairec | Out-Null
$base = "https://huggingface.co/datasets/valeriol29/KuaiRec/resolve/dc658a7928af7eec258ab3ba12ee0280513db238"
curl.exe -fL "$base/interactions_big/train/0000.parquet" -o data/kuairec/big.parquet
curl.exe -fL "$base/item_categories/train/0000.parquet" -o data/kuairec/categories.parquet
$lock = "2ee42a0fe1e1763832cab1f5b1cd59c851719132db86b4c15e688b2158b02ca6"
& $python -W error -m relimarkov.adaptive_study test --data data/kuairec --lock-sha256 $lock --out outputs/replication
```

The output directory must be new. Compare `adaptive-final.json` with the [published aggregate](results/adaptive-final.json). A reproduction uses the same observations and supplies no new independent evidence. Report differences in software or floating-point behavior. Keep the published lock unchanged.

## Reproduce calibration separately

Place only [the first KuaiRand-1K log and mapped metadata](reproduce.md#exact-inputs-for-the-public-results) in `data/kuairand`. Use `log_standard_4_08_to_4_21_1k.csv` and `item_features_mapped.csv`. The second KuaiRand log plays no role in 3.0.

```powershell
& $python -W error -m relimarkov.adaptive_study calibrate --data data/kuairec --april data/kuairand --out outputs/calibration
```

Compare the resulting [weights](results/adaptive-weights.json), all nine score columns, context masses, input hashes and seed lists. Calibration reads the full file checksum and checks timestamp availability. It limits KuaiRec modeling rows to dates before August 16. The one-time test used a new fit through August 15, with no further weight selection.

## File map

| File | Purpose |
|---|---|
| [adaptive.py](../relimarkov/adaptive.py) | Causal contexts, weight table, ablations and bootstrap |
| [adaptive_study.py](../relimarkov/adaptive_study.py) | Input checks, chronological splits and isolated commands |
| [group_tags.py](../relimarkov/group_tags.py) | Unordered groups, rolling histories, shuffles and relevance |
| [test_adaptive.py](../tests/test_adaptive.py) | Leakage tests, exact arithmetic and reproducibility checks |
| [adaptive_demo.py](../relimarkov/adaptive_demo.py) | Example without raw data |

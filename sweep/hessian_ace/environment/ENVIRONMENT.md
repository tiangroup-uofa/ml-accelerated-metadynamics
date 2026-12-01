# Environment

Used for `sweep/hessian_delta`, `sweep/hessian_ace` and `sweep/hessian_topology`.

| component | version / identification |
|---|---|
| Python | 3.12.10 (Windows x64); exact packages in `requirements.lock.txt` |
| PyTorch | 2.9.1 CPU wheel, float64 |
| MACE | mace-torch 0.3.17; MACE-OFF23 **small**, `MACE-OFF23_small.model`, SHA-256 `165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f` (ASL licence; downloaded by `mace_off`, not committed) |
| xTB | 6.7.1pre (5071a88), Windows build, `--gfn 2`, charge 0, closed shell, default 300 K electronic temperature; `--acc 0.01` for gradients used in differences; `--hess` defaults (step 0.005 bohr) where stated |
| Julia | 1.11.7; `julia/Project.toml`, `julia/Manifest.toml` |
| ACEpotentials.jl | 0.10.3 |
| Sella | 2.6.0 |
| hardware | Intel i7-11700F (8 cores, 16 threads), 32 GB RAM, Windows 11; no GPU used |

Threading: MACE 4 threads per process in saddle searches (3–4 processes), 8 in timings; ACE features 14 Julia
threads; xTB 1 thread per call, 8–12 calls in parallel.

## Install

```bash
python -m venv env && env/Scripts/python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
env/Scripts/python -m pip install -r requirements.lock.txt      # on Linux: env/bin/python
julia --project=julia -e 'using Pkg; Pkg.instantiate()'          # Julia 1.11.7
# xtb 6.7.1: conda install -c conda-forge xtb=6.7.1, or a release binary
cp ../env.example.sh ../env.sh     # then edit the paths
```

`numpy` is newer than the `<2.3` pin recommended in `SETUP.md`; it worked here with mace-torch 0.3.17.
Feature caches (`data/feat_*.npz`, about 1 GB each for the large bases) are rebuilt by `gen_feat.py` / `gen_feat2.py`.

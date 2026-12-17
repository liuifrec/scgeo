# Install ScGeo

[Overview](OVERVIEW.md) · [Quick start](QUICKSTART.md) · [Bioconda](BIOCONDA.md) · [API reference](https://github.com/liuifrec/scgeo/blob/v0.2.1/docs/api_reference.md) · [Reproducibility](REPRODUCIBILITY.md)

For a new analysis, use **ScGeo 0.2.1** in a fresh Python 3.12 environment.
The core package includes AnnData, numerical analysis and plotting. You can run
the [synthetic example](QUICKSTART.md#try-the-complete-example) without Scanpy
or a data download.

## Choose an installation

| Goal | Use |
| --- | --- |
| Analyze an AnnData object | [PyPI 0.2.1](#create-a-python-environment) on Linux, macOS or Windows |
| Install the core package with conda | [Bioconda 0.2.1](#use-conda-to-manage-the-environment) on Linux, macOS or WSL |
| Run the 12 tutorial notebooks | The [0.2.0 tutorial environment](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/tutorials/v0.2.0/README.md). The notebooks check the exact release. |
| Reproduce a paper result | The original [paper environments and package checkpoint](REPRODUCIBILITY.md) |
| Recreate a public gallery figure | The [recorded source commit for that workflow](https://github.com/liuifrec/scgeo-notebooks/blob/9aa5631a1b9399453e81dedbd9668f7c652ac2d3/notebooks/applications/results/README.md) |
| Import CellPhoneDB results and join receiver programs | A [development source installation](#development-installation) with the [communication APIs](COMMUNICATION.md) |

## Create a Python environment

Check that `python` selects the interpreter you want, then create an isolated
environment in your project directory.

```bash
python --version
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or macOS, or
`.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

Install [ScGeo 0.2.1 from PyPI](https://pypi.org/project/scgeo/0.2.1/) with
Scanpy. For the core package alone, use `python -m pip install scgeo==0.2.1`
as the first command.

```bash
python -m pip install "scgeo[scanpy]==0.2.1"
python -m pip check
python -c "import scgeo; print(scgeo.__version__)"
```

The last command should print `0.2.1`. Continue to the [quick start](QUICKSTART.md).

## Use conda to manage the environment

On Linux, macOS or WSL, install the core package directly from Bioconda. If
`scgeo` already exists, choose a new environment name in both commands.

```bash
conda create -n scgeo --override-channels -c conda-forge -c bioconda --strict-channel-priority python=3.12 scgeo=0.2.1
conda activate scgeo
conda list scgeo --show-channel-urls
python -c "import scgeo; print(scgeo.__version__)"
```

Look for channel `bioconda` and version `0.2.1`. The [Bioconda guide](BIOCONDA.md#verify-the-channel-installation)
shows the observed build and how to check your own installation.

On native Windows, or if you want pip extras in a conda environment, use
the following commands in place of the Bioconda installation. Choose an
unused environment name and install any conda dependencies before pip.

```bash
conda create -n scgeo -c conda-forge python=3.12 pip
conda activate scgeo
python -m pip install "scgeo[scanpy]==0.2.1"
python -m pip check
```

### Check the active Jupyter kernel

Run this cell in the notebook to check which interpreter and package it uses.
Activating a terminal environment leaves a running kernel unchanged.

```python
import sys
import scgeo

print(sys.executable)
print(scgeo.__version__, scgeo.__file__)
```

If the paths point elsewhere, select the kernel for the intended environment
and restart it. For exact source deployments, see [JupyterHub preflight](JUPYTERHUB_PREFLIGHT.md).

## Feature-specific dependencies

Choose the packages needed for your analysis. These pip examples assume a
Python environment with the core package. For upstream models such as scVI
or CellRank, prepare their outputs separately before using them in ScGeo.

| Workflow | Install with pip |
| --- | --- |
| Scanpy, including `tl.alignment_driver_genes` | `python -m pip install "scgeo[scanpy]==0.2.1"` |
| Scanpy, JupyterLab and ipykernel | `python -m pip install "scgeo[scanpy,notebook]==0.2.1"` |
| Scanpy and scVelo | `python -m pip install "scgeo[scanpy,scvelo]==0.2.1"` |
| CELLxGENE Census access | `python -m pip install "scgeo[census]==0.2.1"` |
| `pp.build_reference_pool` and search with the default backend | `python -m pip install pynndescent` |
| Census reference pools | `python -m pip install "scgeo[census]==0.2.1" pynndescent` |
| `tl.paga_composition_stats(method="gee")` | `python -m pip install statsmodels` |

Scanpy may already have installed PyNNDescent and statsmodels. Choose the
statistical method explicitly because GEE and bootstrap summaries answer
different questions. See [package metadata](../pyproject.toml) for all extras.

### Python 3.9 and PyNNDescent

With Python 3.9 and Numba 0.60.0, PyNNDescent 0.7.0 can fail during index
compilation ([upstream issue #288](https://github.com/lmcinnes/pynndescent/issues/288)).
For reference-pool workflows on Python 3.9, including Census, constrain
PyNNDescent when installing the other dependencies.

```bash
python -m pip install "scgeo[scanpy]==0.2.1" "pynndescent<0.7"
python -m pip check
```

## Platform and verification scope

ScGeo requires Python 3.9 or later. Optional tools can have narrower platform
support. The `scgeo.bench` profiler uses the Unix `resource` module, so run it
on Linux, WSL or macOS. Core analysis and plotting also support native Windows.
The [packaging workflow](../.github/workflows/packaging.yml) and
[release record](RELEASING.md) describe the checks for individual releases.

## Development installation

The [communication APIs](COMMUNICATION.md) are available in the
[development source](https://github.com/liuifrec/scgeo/tree/111f46d13e79c8cf828458245d438081d7d69fc9)
and absent from the 0.2.1 distributions. Both report `0.2.1`. To use these
APIs, install the exact commit with Git in a fresh environment. Check the
functions and record the full commit alongside your dependency versions.

```bash
python -m pip install "scgeo[scanpy] @ git+https://github.com/liuifrec/scgeo.git@111f46d13e79c8cf828458245d438081d7d69fc9"
python -m pip check
python -c "import scgeo as sg; print(sg.get.cellphonedb_results, sg.get.communication_evidence)"
```

For an editable checkout, clone the repository and record the checked-out commit.

```bash
git clone https://github.com/liuifrec/scgeo.git
cd scgeo
git rev-parse HEAD
python -m pip install -e ".[dev,scanpy]"
python -m pytest -q -m "not integration"
```

The [development environment file](../environment-user.yml) installs a
conda-forge stack and a moving snapshot of `main`. For reproducibility,
preserve the resolved dependencies as well as the package commit.

## Local conda builds and manuscript reproduction

The [local conda recipe](../conda-recipe/meta.yaml) builds a checkout.
The [original Bioconda submission](../packaging/bioconda/recipes/scgeo)
records the historical 0.1.0 recipe. See the [0.2.1 recipe record](BIOCONDA.md#accepted-021-recipe)
for the published source and checksum.

For the paper, use checkpoint `9a0ed16cbaa57f935f9c9bc87d1643a25b51012c`
and the [recorded environments and input checksums](REPRODUCIBILITY.md).

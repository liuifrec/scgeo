# Install ScGeo from Bioconda

[Overview](OVERVIEW.md) · [Installation](INSTALLATION.md) · [Quick start](QUICKSTART.md) · [Release record](RELEASING.md)

The Bioconda package supplies **ScGeo 0.2.1** and its core dependencies.
Use this route on Linux, macOS or WSL. For native Windows or workflows that
need Scanpy, scVelo, JupyterLab or Census, see [installation options](INSTALLATION.md).

## Verify the channel installation

Create a fresh environment. If `scgeo` already exists, choose a different
environment name in both the creation and activation commands.

```bash
conda create -n scgeo --override-channels -c conda-forge -c bioconda --strict-channel-priority python=3.12 scgeo=0.2.1
conda activate scgeo
conda list scgeo --show-channel-urls
python -c "import scgeo; print(scgeo.__version__)"
```

Check the package name, version, build and channel. The import should print
`0.2.1`. If conda cannot resolve the package, inspect the available builds.

```bash
conda search --override-channels -c conda-forge -c bioconda scgeo=0.2.1 --info
```

### Observed JupyterHub installation

A JupyterHub terminal check in the `scgeo-bioconda-021` environment returned
the following package record and import result.

| Package | Version | Build | Channel | `scgeo.__version__` |
| --- | --- | --- | --- | --- |
| `scgeo` | `0.2.1` | `pyhdfd78af_0` | `bioconda` | `0.2.1` |

This check confirms the installed package record and a successful Python import
in that terminal. Notebook kernels, individual APIs and analysis outputs require
separate checks. Compare the [active kernel](INSTALLATION.md#check-the-active-jupyter-kernel)
and run the [synthetic example](QUICKSTART.md#try-the-complete-example) to
inspect a state report and figure.

## Accepted 0.2.1 recipe

[Bioconda PR #72261](https://github.com/bioconda/bioconda-recipes/pull/72261)
merged on 29 November 2026. The recipe builds ScGeo from the
[PyPI 0.2.1 source distribution](https://pypi.org/project/scgeo/0.2.1/#files).

| Record | Value |
| --- | --- |
| Source archive | [scgeo-0.2.1.tar.gz](https://pypi.org/packages/source/s/scgeo/scgeo-0.2.1.tar.gz) |
| Source SHA-256 | `ad68e4a8261cad89e238807a16f816fbd4f5021e712e6ef9eecee2e729ba0774` |
| Recipe | [Merged meta.yaml](https://github.com/bioconda/bioconda-recipes/blob/9358e978f1d3147a0829929f257fdc1d065763e9/recipes/scgeo/meta.yaml) at [9358e97](https://github.com/bioconda/bioconda-recipes/commit/9358e978f1d3147a0829929f257fdc1d065763e9) |
| Build | `0`, `noarch: python` |
| Required Python | `>=3.9` |
| Maintainer | `liuifrec` |

The SHA-256 above identifies the source archive. Bioconda builds a separate
package with its own checksum. For a reproducible analysis, record the resolved
environment and the actual build from [Bioconda’s package files](https://anaconda.org/bioconda/scgeo/files).
The [native public-data gallery](https://github.com/liuifrec/scgeo-notebooks/blob/9aa5631a1b9399453e81dedbd9668f7c652ac2d3/notebooks/applications/results/README.md)
records the source commits used to generate its figures.

## Historical 0.1.0 submission

The [original recipe PR #70318](https://github.com/bioconda/bioconda-recipes/pull/70318)
merged on 19 November 2026. The [archived submission](../packaging/bioconda/recipes/scgeo)
retains that version’s recipe and test script. BiocondaBot maintains subsequent
version updates upstream.

### Exact release source

| Record | Original 0.1.0 release |
| --- | --- |
| Source archive | [scgeo-0.1.0.tar.gz](https://pypi.org/packages/source/s/scgeo/scgeo-0.1.0.tar.gz) |
| Source SHA-256 | `87928f91cd5ecbe06347e5ea9f290602030e0af2a7f7a3fd831daaf488cea175` |
| Package source | [v0.1.0](https://github.com/liuifrec/scgeo/tree/6ab8a8ea4144f66613812b7b79976b1a67ad29d1) at `6ab8a8ea4144f66613812b7b79976b1a67ad29d1` |
| Verification | [Production publication](https://github.com/liuifrec/scgeo/actions/runs/38692949218) · [Recipe workflow](https://github.com/liuifrec/scgeo/actions/runs/38693957389) · [Bioconda Linux job](https://github.com/bioconda/bioconda-recipes/actions/runs/42973817032/job/130368679807) |

The original recipe workflow tested the source distribution on Linux and
macOS. Bioconda’s separate Linux job ran the package and container checks.
Its OSX-64 job skipped the noarch build.

## Official guidance

[ScGeo recipe](https://bioconda.github.io/recipes/scgeo/README.html) ·
[Bioconda FAQ](https://bioconda.github.io/faqs.html) ·
[Updating a recipe](https://bioconda.github.io/contributor/updating.html) ·
[Contributor workflow](https://bioconda.github.io/contributor/workflow.html)

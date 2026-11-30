# Bioconda distribution status

**Checked 1 December 2026.** The [original 0.1.0 recipe PR #70318](https://github.com/bioconda/bioconda-recipes/pull/70318) merged on 19 November 2026 (UTC). The automated [update PR #72261](https://github.com/bioconda/bioconda-recipes/pull/72261) initially targeted 0.2.0, advanced to 0.2.1, and merged on 29 November 2026 at 06:39 UTC. No duplicate version-bump PR is needed for this update.

## Accepted 0.2.1 recipe

| Item | Verified upstream recipe record |
| --- | --- |
| Version | `0.2.1` |
| Build number / architecture | `0` / `noarch: python` |
| Merge commit | [`9358e97`](https://github.com/bioconda/bioconda-recipes/commit/9358e978f1d3147a0829929f257fdc1d065763e9) |
| Recipe | [Exact merged recipe](https://github.com/bioconda/bioconda-recipes/blob/9358e978f1d3147a0829929f257fdc1d065763e9/recipes/scgeo/meta.yaml) |
| Source URL | https://pypi.org/packages/source/s/scgeo/scgeo-0.2.1.tar.gz |
| Source SHA256 | `ad68e4a8261cad89e238807a16f816fbd4f5021e712e6ef9eecee2e729ba0774` |
| Python | `>=3.9` |
| Maintainer | `liuifrec` |

The upstream recipe uses the PyPI source archive (not GitHub main), retains the core dependencies and minor-version run export, and imports the ScGeo modules and checks the runtime version and callable `tl.robust_shift`. Mergify approved the successful autobump. This verifies recipe acceptance and its declared source digest, not the checksum of a built conda artifact or a fresh installation from the production channel. Bioconda builds/tests again on merge and uploads successful builds; the channel can be checked separately. The current live 0.2.1 channel record and PyPI file hashes have not yet been independently confirmed in this review.

## Verify the channel installation

On Linux/macOS (or Linux in WSL), check that the matching version is available:

```bash
conda search --override-channels -c conda-forge -c bioconda scgeo=0.2.1 --info
```

If a build is listed, create a fresh environment rather than changing an analysis environment:

```bash
conda create -n scgeo-bioconda-021 --override-channels -c conda-forge -c bioconda --strict-channel-priority python=3.12 scgeo=0.2.1
conda activate scgeo-bioconda-021
conda list scgeo --show-channel-urls
python -c "import scgeo as sg; print(sg.__version__); assert sg.__version__ == '0.2.1'; assert callable(sg.tl.robust_shift); assert callable(sg.pl.geometry_dynamics_atlas); assert callable(sg.pl.recovery_compass); assert callable(sg.pl.shift_curves); assert callable(sg.pl.shift_embedding)"
```

Expected runtime version: `0.2.1`. Record the actual channel/build string and smoke-test output before certifying a native installation. Optional Scanpy, scVelo, notebooks and Census dependencies are not part of the core conda recipe. Native Windows users should use pip or conda-plus-pip. See [Installation](INSTALLATION.md) for the verified pip baseline and optional dependencies.

[Browse real native 0.2.1 figures](https://github.com/liuifrec/scgeo-notebooks/blob/9aa5631a1b9399453e81dedbd9668f7c652ac2d3/notebooks/applications/results/README.md) generated from the tested source commit. Their source-run provenance is distinct from installation of a packaged distribution.

## Historical 0.1.0 submission

The original acceptance and immutable source record are retained below. The files under `packaging/bioconda/recipes/scgeo/` in this repository are the historical submission snapshot, not the live upstream 0.2.1 recipe. BiocondaBot manages the upstream recipe's version bumps.

## Exact release source

The original 0.1.0 submission built the published PyPI source distribution, not GitHub main:

- Version: `0.1.0`
- Source: `https://pypi.org/packages/source/s/scgeo/scgeo-0.1.0.tar.gz`
- Source SHA256: `87928f91cd5ecbe06347e5ea9f290602030e0af2a7f7a3fd831daaf488cea175`
- Package source tag: `v0.1.0`
- Package source commit: `6ab8a8ea4144f66613812b7b79976b1a67ad29d1`
- Successful production publishing run: `38692949218`

The source checksum is the same one approved on TestPyPI and verified during
production publication. Bioconda builds its own conda artifact from those source
bytes; this is not another PyPI upload or a change to the published package.

## Files to submit

Copy exactly these two files, preserving the filenames:

| This repository | In a fork of bioconda/bioconda-recipes |
| --- | --- |
| `packaging/bioconda/recipes/scgeo/meta.yaml` | `recipes/scgeo/meta.yaml` |
| `packaging/bioconda/recipes/scgeo/run_test.sh` | `recipes/scgeo/run_test.sh` |

Do not copy the GitHub workflow, this guide, data or compiled packages into the
upstream recipe submission. Leave the local-development recipe in
`conda-recipe/meta.yaml` unchanged.

The channel recipe adds a minor-version run export for the 0.x release and
uses `matplotlib-base`. Census, Scanpy, scVelo and notebooks remain optional;
they are not made core conda dependencies. Test-only pip and packaging checks
are in `run_test.sh`, because Bioconda's runtime-only container tests do not
include dependencies listed in `test.requires`.

## Submission record and maintainer follow-up

The original PR was submitted using the following process. It has since merged; this is the historical submission record, not an instruction to submit it again.

1. Fork `bioconda/bioconda-recipes` into the `liuifrec` account. No separate
   Bioconda account, upload token or Trusted Publisher is needed for this route.
2. Create a branch such as `add-scgeo-0.1.0` from the up-to-date upstream default
   branch. Confirm that no existing recipe or channel package already covers it.
3. Add the two files above, then open an upstream pull request. Proposed title:
   `Add scgeo 0.1.0`.
4. Let Bioconda's lint, builds and isolated tests run. They are separate from the
   checks in this repository and may require maintainer approval for a first-time
   contributor. Address errors without skipping tests merely to obtain a pass.
5. Once checks pass, request maintainer review using the process in the current
   Bioconda contribution guide. Maintainers merge approved recipes; the upstream
   infrastructure builds and uploads to its channel.

The upstream [recipe workflow](https://github.com/liuifrec/scgeo/actions/runs/38693957389)
built and tested the released sdist on Linux and macOS. Its build-tools
environment selects Python 3.12, while conda-build resolves the package test
environment separately; use the logs to identify the actual runtime version.
The [Bioconda Linux job](https://github.com/bioconda/bioconda-recipes/actions/runs/42973817032/job/130368679807)
also built the native package and passed its dependency, smoke, and runtime
container tests. The green Bioconda OSX-64 job skips this noarch build, so it is
not an independent macOS runtime test. These checks do not rerun manuscript analyses.


## Official guidance

- https://bioconda.github.io/recipes/scgeo/README.html
- https://anaconda.org/bioconda/scgeo/files
- https://bioconda.github.io/faqs.html
- https://bioconda.github.io/contributor/updating.html
- https://bioconda.github.io/contributor/workflow.html

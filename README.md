<p align="center">
  <img width="340" src="https://raw.githubusercontent.com/liuifrec/scgeo/111f46d13e79c8cf828458245d438081d7d69fc9/docs/assets/ScGeo_logo.png" alt="ScGeo compass and branching cells">
</p>

# ScGeo

**Measure how cell states shift across conditions.** ScGeo is a Python package for single-cell data. Use an AnnData object to compare biological samples, check whether a shift persists across representations and relate its direction to RNA velocity.

**[Install](https://github.com/liuifrec/scgeo/blob/main/docs/INSTALLATION.md) · [Quick start](https://github.com/liuifrec/scgeo/blob/main/docs/QUICKSTART.md) · [Plotting gallery](https://github.com/liuifrec/scgeo/blob/main/docs/PLOTTING_GALLERY.md) · [Guides](https://github.com/liuifrec/scgeo/blob/main/docs/OVERVIEW.md) · [API reference](https://github.com/liuifrec/scgeo/blob/v0.2.1/docs/api_reference.md) · [Notebooks](https://github.com/liuifrec/scgeo-notebooks) · [Paper](https://doi.org/10.1093/bioadv/vbag266)**

## Do two stimuli shift cells in the same direction?

In a study of human hematopoietic stem and progenitor cells (GSE249479), the TNF and LPS shifts from the PBS control were **89.9° apart** in the lymphoid group. Their lengths were similar, at 4.14 and 3.73 SVD units.

![Arrows from a shared PBS origin form angles of 72.6° in quiescent HSCs, 58.8° in activated HSCs and 89.9° in the lymphoid group.](https://raw.githubusercontent.com/liuifrec/scgeo-notebooks/548d4ff7fb5f96c54f886cc457261f8752ded4ab/notebooks/applications/results/gse249479/figures/02_direction.svg)

*The diagram shows differences between group centers in 50 dimensions. The arrows summarize pooled cells because biological replicate IDs were unavailable. They do not trace individual cell paths.*

[Full-size figure](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse249479/figures/02_direction.svg) · [Inspect the values](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse249479/selected_results.json) · [Open the notebook](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse249479/GSE249479_inflammation_results.ipynb) · [Browse public figures](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/README.md)

## Install

Choose one route for **ScGeo 0.2.1**. For pip, start in a fresh Python environment. We recommend Python 3.12.

**[PyPI](https://pypi.org/project/scgeo/0.2.1/)**

```bash
python -m pip install scgeo==0.2.1
```

**[Bioconda](https://github.com/liuifrec/scgeo/blob/main/docs/BIOCONDA.md#verify-the-channel-installation)** on Linux, macOS or WSL. Choose a different name if `scgeo` already exists.

```bash
conda create -n scgeo --override-channels -c conda-forge -c bioconda --strict-channel-priority python=3.12 scgeo=0.2.1
conda activate scgeo
```

Check the active interpreter with `python -c "import scgeo; print(scgeo.__version__)"`. See [installation options](https://github.com/liuifrec/scgeo/blob/main/docs/INSTALLATION.md) for Scanpy, JupyterLab, scVelo and source installs.

## A first analysis

To try ScGeo without a dataset, run the [720-cell example](https://github.com/liuifrec/scgeo/blob/main/docs/QUICKSTART.md#try-the-complete-example) and compare your estimates with the three simulated shifts.

For your own `adata`, use PCA coordinates in `adata.obsm["X_pca"]`. The columns `condition`, `cell_type` and `sample` belong in `adata.obs`. Here, each sample is an independent donor or animal in one condition.

```python
import scgeo as sg

sg.tl.robust_shift(
    adata, rep="X_pca", by="cell_type",
    condition_key="condition", group0="control", group1="treated",
    sample_key="sample", center="geometric_median", n_boot=500, seed=7,
)
report = sg.get.state_report(adata, node_key="cell_type")
print(report[["state", "delta_norm", "n_samples0", "n_samples1", "bootstrap_unit"]])
sg.pl.state_evidence_panel(report)
```

Read `delta_norm` as the distance between condition centers in the chosen representation. Check how many samples contributed to each center before interpreting the interval. A large shift can occur even when the proportion of cells in that state barely changes.

## Questions ScGeo can help answer

| Question | What to inspect |
| --- | --- |
| Does the result depend on the representation? | [Agreement across representations and local neighborhood overlap](https://github.com/liuifrec/scgeo/blob/main/docs/ANALYSIS_LAYERS.md) |
| Which genes contribute to the shift? | [Signed contributions, programs and response curves](https://github.com/liuifrec/scgeo/blob/main/docs/EXPLAIN_SHIFT.md) |
| What if a state is rare in controls? | [Sample coverage, expression and PAGA composition](https://github.com/liuifrec/scgeo/blob/main/docs/CONDITION_SPARSE_STATES.md) |
| Do shifts agree with a fitted velocity field? | [Alignment, discordance and missing evidence](https://github.com/liuifrec/scgeo/blob/main/docs/GEOMETRY_VELOCITY_INTERPRETATION.md) |
| Which results can I show together? | [State response compass](https://github.com/liuifrec/scgeo/blob/main/docs/COMPASS_EVIDENCE.md) · [Geometry and dynamics atlas](https://github.com/liuifrec/scgeo/blob/main/docs/GEOMETRY_DYNAMICS_ATLAS.md) |

**Development source only.** The [CellPhoneDB guide](https://github.com/liuifrec/scgeo/blob/main/docs/COMMUNICATION.md) connects candidate interactions with receiver programs and state shifts. These functions require a source revision newer than the 0.2.1 release.

## Plotting examples

**[Browse the full plotting gallery →](https://github.com/liuifrec/scgeo/blob/main/docs/PLOTTING_GALLERY.md)**

**Why do the streamlines stop before the upper island?** In this synthetic example, the gap contains no cells, so ScGeo leaves it blank. The teal streamlines show local direction where enough nearby cells have consistent vectors.

![Synthetic branching velocity field with a gap before the upper island. Open circles mark control state centers and filled dots mark treated centers.](https://raw.githubusercontent.com/liuifrec/scgeo/a971251e85c98f9c24e1b081645de88e96f0354b/docs/assets/velocity_paga_stream.png)

*Open circles mark control state centers. Filled dots mark treated centers. The streamlines interpolate the supplied vectors and cannot establish the paths of individual cells.*

[Full-size figure](https://github.com/liuifrec/scgeo/blob/main/docs/assets/velocity_paga_stream.png) · [Recreate this plot](https://github.com/liuifrec/scgeo/blob/main/docs/VELOCITY_FIELDS.md#run-the-offline-gallery) · [Compare conditions](https://github.com/liuifrec/scgeo/blob/main/docs/EMBEDDING_FACETS.md) · [Pancreas example](https://github.com/liuifrec/scgeo/blob/main/docs/REAL_DATA_PLOTTING.md#pancreas-render-the-upstream-projected-velocity) · [Interpret a report](https://github.com/liuifrec/scgeo/blob/main/docs/RESULT_INTERPRETATION.md)

## Controlled benchmarks

The [simulation protocol](https://github.com/liuifrec/scgeo/blob/main/docs/revision/BENCHMARK_PROTOCOL.md) tests where a conclusion can fail. In `balanced_replicate_heterogeneity`, sample offsets average to zero within each condition. In `batch_condition_confounding`, batch tracks condition and the biological effect is **non-identifiable** without additional design information.

## From the method to the paper

Follow [hematopoietic recovery after irradiation](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/manuscript/README.md) from the input data to the published figures. For reproduction, use the [frozen checkpoints and environments](https://github.com/liuifrec/scgeo/blob/main/docs/REPRODUCIBILITY.md) recorded for the paper.

## Cite ScGeo

Liu Y-C, Yoshida K. [ScGeo reveals non-canonical trajectories beyond RNA velocity in radiation-induced hematopoietic recovery](https://doi.org/10.1093/bioadv/vbag266). *Bioinformatics Advances* **6**(1), vbag266 (2026).

[BibTeX](https://github.com/liuifrec/scgeo/blob/main/CITATION.bib) · [RIS](https://github.com/liuifrec/scgeo/blob/main/CITATION.ris) · [CITATION.cff](https://github.com/liuifrec/scgeo/blob/main/CITATION.cff) · [Methods guide](https://github.com/liuifrec/scgeo/blob/main/docs/CITING.md) · [Release notes](https://github.com/liuifrec/scgeo/blob/main/CHANGELOG.md) · [Report an issue](https://github.com/liuifrec/scgeo/issues) · [MIT license](https://github.com/liuifrec/scgeo/blob/main/LICENSE)

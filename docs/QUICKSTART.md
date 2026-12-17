# From AnnData to a state report

[Overview](OVERVIEW.md) · [Installation](INSTALLATION.md) · [Release API](https://github.com/liuifrec/scgeo/blob/v0.2.1/docs/api_reference.md) · [Interpret results](RESULT_INTERPRETATION.md) · [Notebooks](COMPANION_NOTEBOOKS.md)

## Try the complete example

After [installing ScGeo](INSTALLATION.md), save [quickstart.py](https://raw.githubusercontent.com/liuifrec/scgeo/v0.2.1/examples/quickstart.py) and run it from the folder where you saved it. The script creates 720 cells in three states with four independent simulated samples per condition. It requires only the core package.

```bash
python quickstart.py --output-dir results/quickstart
```

From a repository checkout, use `python examples/quickstart.py --output-dir results/quickstart` instead. Both routes use the [same example](../examples/quickstart.py).

### Read the first result

Open `results/quickstart/state_report.csv`. With seed 7 and 100 sample bootstrap draws, the estimates should be close to these values.

| State | Shift added to the simulated coordinates | Estimated distance (`delta_norm`) |
| --- | --- | ---: |
| A | (1.1, 0.3, 0) | 1.160 |
| B | (0.4, 0, 0) | 0.412 |
| C | (0, 0, 0) | 0.044 |

![State A has the largest estimated displacement, followed by B. State C has a small nonzero estimate despite zero simulated displacement.](assets/quickstart_displacement.png)

**Why does State C have a nonzero distance?** The simulated samples vary even when their underlying shift is zero. Distance is nonnegative, so sampling variation alone can give a positive estimate. A bootstrap interval for this magnitude cannot by itself establish a treatment effect.

Check `n_samples0` and `n_samples1` (both 4) and `bootstrap_unit` (`sample`). This run uses just one representation, `X_toy`. The report marks stability, local geometry and dynamics as unavailable or `not_computed`. The script also saves `state_evidence_panel.png`, its SVG counterpart and the run settings in `metadata.json`.

[See how the simulation works](https://github.com/liuifrec/scgeo-notebooks/blob/main/docs/SIMULATION_DESIGN.md) · [Browse a public-data comparison](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse249479/README.md)

## Use your own AnnData object

Choose the reference and comparison labels before estimating displacement. This example uses **independent samples in each group**. Check that all rows in the coordinates and metadata refer to the same cells in the same order.

| Field | What it should contain |
| --- | --- |
| `adata.obs["condition"]` | Group labels, here `control` and `treated` |
| `adata.obs["cell_type"]` | State or cluster labels defined consistently across groups |
| `adata.obs["sample"]` | A unique identifier for each independent biological sample |
| `adata.obsm["X_pca"]` | Finite cell coordinates in a common PCA basis |

If the same donor contributed to both conditions, use a design that preserves the pairing. See the [paired donor example](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/regulatory_communication/gse96583/review_closeout_v3/application.executed.ipynb). If replicate IDs are unavailable, report a descriptive comparison. Splitting cells into artificial groups cannot recover biological replication.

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

ScGeo stores the results under `adata.uns["scgeo"]`. Use `report.to_csv("state_report.csv", index=False)` to save one row per state. Keep the [input and environment records](REPRODUCIBILITY.md) with the report.

## Add representation stability when another representation is available

If you have already fitted an scVI model for the same cells and stored its coordinates in `X_scvi`, compare the two representations. Choose them for scientific reasons before examining the result.

```python
if "X_scvi" in adata.obsm:
    sg.tl.representation_stability(
        adata, reps=["X_pca", "X_scvi"], node_key="cell_type",
        condition_key="condition", group0="control", group1="treated",
        sample_key="sample", n_boot=500, seed=7,
    )
    report = sg.get.state_report(adata, node_key="cell_type")
    sg.pl.state_evidence_panel(report)
```

Inspect `representation_consensus_label` and `representation_coverage_fraction` together. Changing the number of PCs from one fit tests sensitivity within that basis. Reserve UMAP for display. See [analysis layers](ANALYSIS_LAYERS.md).

## Choose the next question

| Question | Continue with |
| --- | --- |
| Did the neighborhoods change? | [Local geometry](ANALYSIS_LAYERS.md#local-geometry) |
| Does a shift align with RNA velocity? | [Geometry and dynamics](GEOMETRY_VELOCITY_INTERPRETATION.md) |
| Did abundance or the distribution change? | [Comparison units](ANALYSIS_LAYERS.md#abundance-and-distribution) and [optional dependencies](INSTALLATION.md#feature-specific-dependencies) |
| What should I report? | [Evidence labels](RESULT_INTERPRETATION.md) and [Methods guide](CITING.md) |

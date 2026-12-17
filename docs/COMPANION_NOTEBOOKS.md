# ScGeo notebooks and public results

[Package overview](OVERVIEW.md) · [Workflow home](https://github.com/liuifrec/scgeo-notebooks) · [Dataset map](https://github.com/liuifrec/scgeo-notebooks/blob/main/docs/DATASET_MAP.md) · [Published results](https://github.com/liuifrec/scgeo-notebooks/blob/main/docs/RESULTS_OVERVIEW.md)

## Learn the released API with controlled simulations

Use the [illustrated simulation guide](https://github.com/liuifrec/scgeo-notebooks/blob/main/docs/SIMULATION_DESIGN.md) to see exactly which effects were planted. The [12 lessons](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/tutorials/v0.2.0/README.md) use ScGeo 0.2.0. Lessons 00–10 generate their own inputs. Lesson 11 optionally reads checksum-verified PBMC or pancreas files.

- Begin with [sample coverage](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/tutorials/v0.2.0/00_input_contract.ipynb) and [a state report](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/tutorials/v0.2.0/01_robust_shift_report.ipynb).
- Use [gene contributions](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/tutorials/v0.2.0/08_shift_explanations.ipynb) to compare a whole state with its local subgroups.
- Try [sparse controls](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/tutorials/v0.2.0/09_sparse_states.ipynb) to see what information survives when a reference center cannot be estimated.

## Find an application or validation setting

The [public gallery](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/README.md) opens without an installation. Choose a row to inspect saved values or follow the workflow that generated them.

| Study | Inspect a result | Follow the analysis |
| --- | --- | --- |
| Mouse hematopoietic recovery · GSE280305 | [Day 8 to day 21 stability](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse280305/GSE280305_native_results.ipynb) | [Post-irradiation analysis](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/manuscript/README.md) |
| Human progenitor cells · GSE249479 | [TNF and LPS shift directions](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse249479/GSE249479_inflammation_results.ipynb) | [Pooled comparison and Augur](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/public_validation/gse249479/README.md) |
| Mouse lung · GSE211713 | [Signed contributions in fibroblasts](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse211713/GSE211713_fibroblast_results.ipynb) | [Molecular analysis](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/v0.2.0/07_gse211713_shift_explanations.ipynb) · [Original cross-sectional study](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/public_validation/gse211713/README.md) |

Use the [pancreas workflow](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/public_validation/pancreas/README.md) to compare geometry with scVelo and CellRank. For calibration and held-out evaluation with known effects, use the [synthetic benchmarks](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/benchmarks/README.md).

### Regulatory programs and candidate communication

The [human application](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/regulatory_communication/gse96583/review_closeout_v3/application.executed.ipynb) preserves pairing within eight donors. The [mouse application](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse211713/communication_closeout_v3/application.executed.ipynb) compares five controls with four late post-irradiation mice. These later analyses require the [development communication APIs](COMMUNICATION.md). The [analysis record](https://github.com/liuifrec/scgeo-notebooks/blob/main/RECONCILIATION_CLOSEOUT.md) documents preprocessing sensitivity and eligibility rules.

## How the repositories fit together

| Goal | What to use |
| --- | --- |
| Analyze new data | [Install ScGeo](INSTALLATION.md) and run a [first analysis](QUICKSTART.md) in Python. |
| Inspect selected public results | Open a gallery or run a viewer against its saved tables and figures. |
| Regenerate a figure | Use the [application guide](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/v0.2.0/README.md) to identify the exact input files, software and settings. |
| Reproduce a manuscript claim | Follow the [frozen checkpoints](REPRODUCIBILITY.md) and [workflow-specific environments](https://github.com/liuifrec/scgeo-notebooks/blob/main/docs/REPRODUCIBILITY_GUIDE.md). |

When adapting a notebook, record the data source, sample unit, code revisions and changes to the original analysis. See [Citing ScGeo](CITING.md).

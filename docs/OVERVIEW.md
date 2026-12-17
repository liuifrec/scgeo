# ScGeo documentation

[Install](INSTALLATION.md) · [Quick start](QUICKSTART.md) · [Plot gallery](PLOTTING_GALLERY.md) · [API reference](https://github.com/liuifrec/scgeo/blob/v0.2.1/docs/api_reference.md) · [Workflows](COMPANION_NOTEBOOKS.md) · [Cite](CITING.md)

## Start from a biological question

A treated sample contains more cells of a particular type. Did that type become more abundant, did its expression profile change, or did both happen? ScGeo measures those changes separately using cell labels and representations already stored in AnnData.

| Question | ScGeo function | Read the result as |
| --- | --- | --- |
| Did the center of the state change? | `tl.robust_shift` | Magnitude and direction in the chosen coordinates |
| Did its relative abundance change? | `tl.paga_composition_stats` | A difference in proportions, conditional on a stated denominator |
| Did its distribution change? | `tl.distribution_test` | A comparison that can detect differences beyond the center |
| Does the result depend on preprocessing? | `tl.representation_stability` | Agreement and coverage across prespecified representations |
| Which cells change neighbors? | `tl.local_geometry_stability` | Neighborhood overlap and local shape distortion |
| Does displacement agree with RNA velocity? | `tl.velocity_shift_alignment` | Alignment with a separately fitted dynamics estimate |
| Which genes contribute to the measured shift? | `tl.explain_shift` | Signed contributions under a verified linear expression mapping |

## A practical workflow

1. **Define the comparison.** Choose the reference, comparison group, state labels and independent samples. For paired data, keep the donor identifier across conditions and choose an analysis that uses the pairing.
2. **Choose the coordinates.** Use a common quantitative representation for both groups. State which alternatives test sensitivity. Different numbers of PCs from the same fit share information.
3. **Make a report.** Run the [quick start](QUICKSTART.md), then check `get.state_report` for counts, displacement and the resampling unit. Missing evidence stays visible.
4. **Examine a second explanation.** For a large displacement, check sample influence and representation agreement. For a small displacement, check whether the distribution changed shape.
5. **Report what the design supports.** Preserve the sample counts, representation, parameters, software version and [input provenance](REPRODUCIBILITY.md). See [analysis layers](ANALYSIS_LAYERS.md) and [result interpretation](RESULT_INTERPRETATION.md) for the evidence behind each label.

### A worked example from mouse hematopoietic recovery

![Scanorama UMAP showing 12 clusters classified as stable effects and two classified as sensitive to representation.](https://raw.githubusercontent.com/liuifrec/scgeo-notebooks/548d4ff7fb5f96c54f886cc457261f8752ded4ab/notebooks/applications/results/gse280305/figures/03_consensus_map.svg)

In GSE280305, **12 of 14 clusters** met the displacement stability rule across two representations for day 8 versus day 21. Clusters 5 and 6 were sensitive to representation choice. The Scanorama UMAP displays 12,000 of 31,605 cells, colored by cluster classification. The [state table](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse280305/state_report.csv) contains the measurements.

Day 8 was already post-irradiation. There was one recorded library per time point, so the comparison describes these samples. [Inspect the plot metadata](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse280305/metadata/03_consensus_map.json) or [browse all 11 plots](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse280305/README.md).

## Choose a figure

| Goal | Guides |
| --- | --- |
| Compare conditions on common axes | [Embedding facets](EMBEDDING_FACETS.md) · [Local velocity fields](VELOCITY_FIELDS.md) |
| Show connectivity, shifts and sample support | [PAGA shift maps](PAGA_SHIFT_MAP.md) · [Response compass](COMPASS_EVIDENCE.md) · [Sparse states](CONDITION_SPARSE_STATES.md) |
| Show genes and programs along the displacement axis | [Shift explanations and curves](EXPLAIN_SHIFT.md) |
| Compare two annotations or cell densities | [Ribbons, chords and densities](STATE_FLOW_AND_DENSITY.md) |
| Combine geometry and fitted dynamics | [Atlas](GEOMETRY_DYNAMICS_ATLAS.md) · [Alignment and interpretation](GEOMETRY_VELOCITY_INTERPRETATION.md) |
| Export panels and their source tables | [Plotting guide](PLOTTING.md) · [Public examples](REAL_DATA_PLOTTING.md) |

## Fit with the single-cell ecosystem

Scanpy and other upstream tools can supply PCA, integrated coordinates, latent representations and annotations. ScGeo uses those inputs, together with compatible dynamics estimates when available. Reserve UMAP for display when quantitative comparisons use another representation.

**Released software.** Use [0.2.1](INSTALLATION.md) for a new analysis. The [0.2.0 lessons](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/tutorials/v0.2.0/README.md) use their own environment to reproduce the original examples.

**Development source.** The [CellPhoneDB importer and receiver program analysis](COMMUNICATION.md) require a [source installation](INSTALLATION.md#development-installation). Check the [source API](api_reference.md) and record the commit. The version string alone cannot distinguish this checkout from 0.2.1.

## Learn, reproduce, and publish

[Choose a notebook](COMPANION_NOTEBOOKS.md) · [Check a JupyterHub deployment](JUPYTERHUB_PREFLIGHT.md) · [Review the benchmarks](revision/BENCHMARK_PROTOCOL.md) · [Reproduce the paper](REPRODUCIBILITY.md) · [Report the method](CITING.md)

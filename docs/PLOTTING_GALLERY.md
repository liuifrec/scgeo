# ScGeo plotting gallery

**ScGeo 0.2.1 on biological studies:** Browse the [41 original native plot exports and results notebooks](https://github.com/liuifrec/scgeo-notebooks/blob/9aa5631a1b9399453e81dedbd9668f7c652ac2d3/notebooks/applications/results/README.md) from three public biological datasets. These are checksum-recorded source-run outputs, distinct from the synthetic and supplied-velocity examples below. The gallery also retains 11 aggregate molecular illustrations and links to the full application notebooks.

Actual output from the 0.2.0 plotting API on public single-cell data and
controlled synthetic examples. The public-data views exercise supplied
annotations, embeddings, and projected velocities; the synthetic examples make
specific display behaviors and known failure modes easy to inspect.

[Plotting guide](PLOTTING.md) · [API reference](api/pl.md) ·
[Public-data source](../examples/real_data_plotting_gallery.py) ·
[Synthetic source](../examples/plotting_gallery.py) · [PAGA shift maps](PAGA_SHIFT_MAP.md) · [Unified atlas](GEOMETRY_DYNAMICS_ATLAS.md) · [Embedding facets](EMBEDDING_FACETS.md)

**Understand the inputs first:** the companion's [illustrated simulation guide](https://github.com/liuifrec/scgeo-notebooks/blob/main/docs/SIMULATION_DESIGN.md) explains the exact synthetic models underlying the v0.2.0 examples, including the distinction between supplied vectors/graphs, fitted PCA, planted expression effects and deliberately unequal capture. Use the [notebook series](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/tutorials/v0.2.0/README.md) for step-by-step execution.

The [unified atlas gallery](../examples/geometry_dynamics_atlas_gallery.py)
assembles a four-panel synthetic geometry–dynamics figure and a minimal
AnnData-only fallback, exporting their source tables. Pass optional,
checksum-pinned public PBMC or pancreas files to see corresponding atlas panels
without running any new kinetics, PAGA, or geometric analysis.

![Actual synthetic ScGeo geometry-dynamics atlas](assets/geometry_dynamics_atlas_synthetic.png)

*The linked source runs the composed four-panel atlas and exports the input tables and plotting manifest; this preview is synthetic.*

## State response compass and sample evidence

![Synthetic stored-evidence compass with pooled sparse-state nodes, effect and alignment panels, individual samples and coverage](assets/compass_stored_evidence.png)

The enriched state remains on the pooled map. Its stored displacement is
retained in the source table but is unavailable as a supported comparison
because the synthetic reference has one cell. The sample panel keeps all
observed sample denominators, including a zero-state sample. Supported states
retain their stored estimates and matching intervals.

![Threshold-selected synthetic expression scores with independently controlled faces and outlines](assets/compass_threshold_selection.png)

The [executable source](../examples/compass_evidence_gallery.py) runs the actual
ScGeo analysis APIs on a fully synthetic fixture, exports five figures with
complete source tables, and checks display/evidence invariance. The second
representation is an orthogonal rotation of the same simulated coordinates;
it exercises coordinate handling and does not provide independent validation.
See the [compass guide](COMPASS_EVIDENCE.md) for source coverage, comparison
scope, shared scales, threshold selection and the optional rendering benchmark.

```bash
python examples/compass_evidence_gallery.py --output-dir results/compass_upgrade --formats png svg pdf
```

## Faceted UMAP and projected velocity

![Synthetic, matched condition-specific velocity streamlines](assets/embedding_facets_synthetic_stream.png)

This is a fully synthetic demonstration from the
[executable faceting gallery](../examples/embedding_facets_gallery.py).
Conditions use common UMAP limits, categorical colors, local-field support
settings and radius; the displayed line directions are constructed vectors,
not observed cell trajectories. The separate
[faceting guide](EMBEDDING_FACETS.md) includes two-way designs and opt-in
checksum-pinned public PBMC3k and pancreas reproduction.

## Caller-owned figures and stored score panels

![Synthetic stored composition table with unavailable effects and probabilities explicitly retained](assets/plotting_composition_missing_evidence.png)

The same executable gallery exercises missing evidence in stored composition
tables. The volcano omits incomplete effect/probability pairs and reports how
many were omitted; bars retain labelled rows for unavailable effects. Missing
p/q values remain unavailable. These are explicitly constructed values for
testing the renderer, not a fitted biological composition test.

![Synthetic atlas and velocity facets composed on one caller-owned canvas](assets/plotting_composed_atlas_facets.png)

The [composition gallery](../examples/plotting_composition_gallery.py) places
the existing atlas and faceting renderers on named axes, with an explicit
horizontal score scale and categorical legend. Its combined `PlotResult`
exports source tables for both sets of panels.

![Three score panel APIs showing synthetic scores with one scale per panel and complete histograms](assets/plotting_composed_score_panels.png)

The score examples use the same illustrative random values in each API to show
rendering behavior. Background drawing is limited to 240 cells per panel while
the histogram includes all 810 scores. The 20 highlighted cells share the
background normalization. These values are **not** fitted biological alignment,
ambiguity, or consensus results. Both previews are copied directly from the
gallery's exported PNGs; PDF, SVG, CSV and JSON are generated by the same run.

```bash
python examples/plotting_composition_gallery.py --output-dir results/plotting_composition --formats png svg pdf
```

These examples exercise the 0.2.0 API. Use the matching source checkout for the example scripts. To reproduce the public-data figures, use the
[real-data instructions](REAL_DATA_PLOTTING.md), including the explicit download
step or your local copies of the checksum-pinned input files. To run the
synthetic gallery without a dataset download:

```bash
python examples/plotting_gallery.py --output-dir results/plotting_gallery --formats png svg pdf
```

Each figure has source CSVs and a JSON manifest with plotting configuration,
software versions, available analysis metadata, and file hashes.

## Mapping, OOD and legacy summary contracts

The [legacy API gallery](../examples/legacy_plotting_gallery.py) uses the same
synthetic generator as the main gallery. Stored distribution/overlap summaries
use unchanged ScGeo methods. Mapping confidence and OOD inputs are explicitly
illustrative scores; no mapping model is fitted. These figures make no
biological or performance claim.

![Synthetic mapping panel retaining query labels outside the reference palette](assets/plotting_legacy_mapping_qc.png)

Novel predicted labels and true missing entries remain visible. The separate
exported legend includes every query prediction, while numeric panels show all
input observations. Every cell retains its identity and display flags.

![Synthetic OOD contour with descriptive threshold and complete group summary](assets/plotting_legacy_ood_landscape.png)

Contours use supported display-bin score means; the source includes means,
counts, bin edges and actual levels. The group summary reports the fraction
above the full-input 95th percentile. Neither outline is a significance test.

![Consensus score highlights and a separate legend on caller-owned axes](assets/plotting_legacy_consensus_structure.png)

This view highlights the 150 largest illustrative scores, sharing an explicit
colorbar axis and a separate legend. Selection counts are exported before
coordinate-based display filtering; the underlying score is not an inferred
biological consensus.

![Synthetic recovery compass with constructed undirected connectivity and display-space summaries](assets/plotting_legacy_recovery_compass.png)

The compass uses constructed topology and supplied vectors. Its coordinate
means and cosine are descriptive display-space quantities, not evidence of
biological recovery. Source tables retain all graph edges, exact arrow
endpoints and missing/insufficient evidence.

```bash
python examples/legacy_plotting_gallery.py --output-dir results/legacy_plotting --formats png svg pdf
```

The same run exports ranking, density/overlap, distribution reports and separate
global statistic/probability scales. All previews above are the actual exported
PNGs; their vector versions and checksummed source tables come from the same run.

## Public PBMC data: annotation associations and rare categories

![Same 662 PBMC query cells shown as a chord diagram of supplied and held-out mapped annotations.](assets/real_pbmc_chord.png)

`state_flow_chord` gives two annotation columns distinct sides, proportional
node arcs, smooth ribbons, and separated label leaders. This actual PBMC3k
example keeps all positive links, including the rare Dendritic and
Megakaryocyte categories. Its companion `state_flow_alluvial` uses the same
counts and colors. Ribbons describe two labels on the same cells; they do not
establish transitions or lineage.

The reference/query split contains 1,976 and 662 cells, respectively. Of the
query cells, 618 have matching supplied and kNN labels and 44 differ. Mapping
uses the supplied PCA representation fitted upstream on the full dataset;
these are descriptive coassignments, not independent accuracy estimates.

See [state associations and density](STATE_FLOW_AND_DENSITY.md) for category
ordering, palettes, missing labels, and full-population count denominators.
The [real-data guide](REAL_DATA_PLOTTING.md) records the exact data sources,
split, mapping parameters, and interpretation limits.

## Public PBMC data: common intensity and relative shape

![Four PBMC annotations shown on common and group-relative density scales.](assets/real_pbmc_density.png)

`embedding_density` uses identical UMAP bins and one smoothing/log transform
per panel. The upper row shares an absolute transformed-count scale. The lower
row sets each annotation's peak to one, revealing the shape of the 37-cell
Dendritic population without implying equal abundance. All 2,003 selected
cells reconcile to the exported raw grid counts in each row.

## Public pancreas data: an existing projected velocity field

![Supplied pancreas E15.5 UMAP and projected velocity displayed as grid arrows and supported streamlines.](assets/real_pancreas_velocity.png)

The CellRank preprocessed pancreas input supplies matching UMAP coordinates and
projected velocities for 2,531 cells. Both panels use the same field inputs and
support criteria. Grid arrows retain proportional lengths with a declared
display multiplier; streamlines trace the supported interpolated field.

The [runnable example](../examples/real_data_plotting_gallery.py) reuses the
upstream fitted vectors. It does not refit kinetics or infer a new trajectory.
This single-day input also provides no condition contrast or biological-sample
replication for a PAGA shift comparison. See the
[recorded validation](validation/real_data_plotting_20261117.json) for source
checksums, count audits, support diagnostics, and code hashes.

## Controlled synthetic examples

The remaining figures use explicitly constructed coordinates, samples, and
connectivity. They demonstrate the interfaces and their limits without making
biological claims.

## Local velocity with explicit support

![Constructed PAGA map with local streamlines over a synthetic branched cell cloud.](assets/velocity_paga_stream.png)

The [local velocity gallery](VELOCITY_FIELDS.md) adds grid arrows and
streamlines to an explicitly synthetic curved-branch fixture. It includes a
real coordinate gap, opposing vectors, and sparse observations to show how
support and directional-coherence masks affect the display. The matching
condition panels use common evaluation coordinates and scale settings.

![Local projected velocity grid with directional-coherence colors.](assets/velocity_field_grid.png)

Run `examples/velocity_field_gallery.py` for these views and their exact source
tables. The vector field is interpolated from supplied projected velocities;
the example does not fit UMAP, PAGA, RNA kinetics, or biological trajectories.

## State connectivity, condition centres, and projected velocity

![Constructed state connectivity on synthetic display coordinates, with distinct condition centres and projected velocity arrows.](assets/paga_shift_map_overview.png)

The [PAGA shift-map gallery](PAGA_SHIFT_MAP.md) demonstrates the upgraded
`paga_shift_map`, including stored alignment colours, composition pies, and
matched displays. Its synthetic coordinates and connectivity fixture are
declared explicitly; the graph is not an inferred biological trajectory.
Run `examples/paga_shift_map_gallery.py` to reproduce these additional views.

## Which states differ, and what evidence is available?

![State evidence with raw displacement intervals, sample counts, representation consensus, and availability.](assets/plotting_state_evidence.png)

`state_evidence_panel` aligns raw magnitude, four simulated samples per
condition, representation consensus, and evidence availability. This first
snapshot precedes the gallery's local-geometry and dynamics analyses, so their
availability is shown explicitly. Magnitude intervals preserve their stored
endpoints and are not automatic significance tests.

## How do contrasts compare in a common coordinate system?

![State effects across two explicitly comparable synthetic contrasts.](assets/plotting_contrast_comparison.png)

`evidence_comparison` draws both contrasts in the same simulated coordinate
system. Its interval legend identifies sample-bootstrap 95% intervals. Supply
different interval types explicitly when showing representation sensitivity;
the renderer never substitutes one uncertainty source for another.

## How much variation is present among biological samples?

![One synthetic sample-center point per biological unit, with condition sample counts and descriptive means.](assets/plotting_biological_replicates.png)

`get.sample_centers` retrieves the exact stored centers and `replicate_effect`
shows coordinate zero. Each point is one simulated sample. The mean shown is
a descriptive mean of sample coordinates, without a fitted interval or test.

## Does alignment agree across declared representation views?

![Stored alignment cosines across an original and rotated representation, with consensus labels.](assets/plotting_representation_alignment.png)

`representation_stability_heatmap` uses a fixed cosine scale centered at zero.
The original and rotated coordinates are related sensitivity views, not
independent validation. Their consensus labels are read from stored analysis.

## How does quantitative alignment relate to a display overlay?

![Stored quantitative alignment beside a linear embedding overlay with compatible projected velocity arrows.](assets/plotting_geometry_dynamics.png)

`velocity_shift_alignment(mode='stored')` retains the quantitative alignment
from `X_toy`. The separate display uses the first two coordinates and their
compatible projected velocities. These synthetic arrows describe condition
contrasts and supplied vectors, not observed longitudinal cell movement.

## Distinguish robustness from coverage

![Diagnostic robustness heatmap with evaluated pass rates and evaluation coverage.](assets/plotting_robustness_coverage.png)

This deliberately constructed missingness fixture is separate from the geometry
example. Two passing settings and one unavailable setting give a pass rate of
2/2 among evaluated settings and evaluation coverage of 2/3. Use
`missing_policy='fail'` when the historical conservative denominator is intended.

## Additional generated views

The same example also exports `consensus_map`, `composition`, and
`local_geometry`. Their source tables let users inspect the plotted values.
The composition example is balanced by construction; it should not suggest an
abundance effect. The linear display and exact rotation are stated in metadata.

For custom panel assembly, plot styling, required-panel validation, large-cell
display sampling, and exact-size exports, use the [plotting guide](PLOTTING.md).

# scgeo.get

ScGeo 0.2.1 · [Complete reference](../api_reference.md) · [All modules](README.md) · [Quick start](../QUICKSTART.md)

Current-checkout reference: [unreleased plotting additions](../../CHANGELOG.md) require the development checkout described in the [plotting guide](../PLOTTING.md).

Signatures and docstrings match the public exports. I/O tables record a small synthetic probe; keys present before and after are not necessarily modified. [How this reference is generated](../contracts/README.md).
**Reports and tables.** Retrieve analysis tables and combine available evidence into a state-level report.

- [`cellphonedb`](#scgeogetcellphonedb)
- [`cellphonedb_results`](#scgeogetcellphonedb_results)
- [`communication_evidence`](#scgeogetcommunication_evidence)
- [`get_available_tables`](#scgeogetget_available_tables)
- [`get_composition_table`](#scgeogetget_composition_table)
- [`get_ood_summary`](#scgeogetget_ood_summary)
- [`get_robustness_table`](#scgeogetget_robustness_table)
- [`get_shift_summary`](#scgeogetget_shift_summary)
- [`get_velocity_alignment_summary`](#scgeogetget_velocity_alignment_summary)
- [`input_contract`](#scgeogetinput_contract)
- [`sample_centers`](#scgeogetsample_centers)
- [`state_report`](#scgeogetstate_report)
- [`table`](#scgeogettable)

### `scgeo.get.cellphonedb`

Adapt the original coverage API to :func:`cellphonedb_results`.

```text
scgeo.get.cellphonedb(
    means,
    *,
    catalog,
    components,
    populations,
    expression,
    context,
    provenance,
    pvalues=None,
    pairs=None,
    min_cells=20,
    expression_threshold=0.1,
    separator='|',
)
```

[View implementation](../../scgeo/get/_cellphonedb_compat.py)


<details>
<summary>Parameters, returns and usage notes</summary>

```text
Adapt the original coverage API to :func:`cellphonedb_results`.

This wrapper performs no independent score parsing or direction resolution.
``context.dataset_id`` maps to ``source_id``; sample_id is a specimen or
condition-specific aliquot. Optional explicit donor_id identifies the
biological individual; biological_unit is retained as supplied metadata.
method1/2/3 map to analysis/statistical_analysis/degs_analysis. ``catalog``,
``populations`` and ``pairs`` map to interaction_catalog, population_coverage
and population_pairs. Components and expression pass to the canonical
coverage screen, with a strict fraction > expression_threshold rule.

Returns the canonical result plus legacy populations/metadata keys and
interaction aliases: dataset_id=source_id, pair=cell_type_pair,
cpdb_mean=mean, specificity_pvalue=pvalue, direction=direction_status.
The canonical mean is always the raw upstream value; estimate is the
coverage-screened value. Native tables survive in input_tables. Explicit
v5 Ligand-Receptor direction takes precedence over receptor flags, correcting
the earlier flags-only policy. Equal/opposing flags no longer exclude or
reverse these database-directed candidates. This is not measured signaling.
```

</details>

### `scgeo.get.cellphonedb_results`

Import one externally generated CellPhoneDB run into an inspectable result.

```text
scgeo.get.cellphonedb_results(
    means,
    *,
    source_id,
    sample_id,
    condition,
    method,
    method_version,
    database_version,
    normalization,
    pvalues=None,
    significant_means=None,
    interaction_scores=None,
    population_coverage=None,
    separator='|',
    expression_threshold=None,
    provenance=None,
    interaction_catalog=None,
    components=None,
    expression=None,
    population_pairs=None,
    min_cells=1,
    donor_id=None,
    pool_id=None,
)
```

[View implementation](../../scgeo/get/_cellphonedb.py)


<details>
<summary>Parameters, returns and usage notes</summary>

```text
Import one externally generated CellPhoneDB run into an inspectable result.

Parameters
----------
means : pandas.DataFrame or path
    Upstream wide means table, with id_cp_interaction, interacting_pair,
    partner_a, partner_b, and cell-type-pair columns. Cell type A expresses
    partner A; cell type B expresses partner B. Names are never inferred by
    splitting interacting_pair, whose genes/complexes can contain underscores.
source_id, sample_id, condition : str
    Explicit context. source_id and sample_id jointly identify a biological
    specimen. Set sample_id=None for a pooled or unspecified specimen; this
    does not supply biological replication. No sample identity is inferred.
method : str
    analysis (simple_analysis is an alias), statistical_analysis, or
    degs_analysis. pvalues are accepted only for statistical_analysis.
method_version, database_version, normalization : str
    Explicit upstream provenance; use the literal 'unknown' when unavailable.
    These assertions are preserved, not independently authenticated.
pvalues, significant_means, interaction_scores : pandas.DataFrame or path, optional
    Matching upstream tables. Interaction and pair sets must match means
    exactly; order can differ. Shared metadata must agree. Missing numeric
    values stay missing. No significance mask or condition test is computed.
population_coverage : pandas.DataFrame or path, optional
    One row per cell_type with n_cells and measurement_status. The status is
    observed (positive count), absent (zero count), or unmeasured (NA count).
    Optional source_id/sample_id/condition columns must match this run.
    Unlisted types have unknown coverage. Extra absent types remain in this
    table without invented interaction rows. Finite estimates for a declared
    absent/unmeasured type are rejected as conflicting evidence.
interaction_catalog : pandas.DataFrame or path, optional
    Complete requested database interaction metadata keyed by id_cp_interaction.
    Original native tables survive in input_tables. Missing native annotations
    are enriched only by this stable ID; conflicts fail. Catalog-only rows
    have unavailable scores. Supply the exact database hash in provenance.
components, expression : pandas.DataFrame or path, optional
    Complete partner/gene membership and per-run cell_type/gene expression
    (mean_expression, fraction_expressing). Both must be supplied together.
    Optional source/sample/condition/donor/pool columns must match this run.
    No missing component measurement is filled with zero.
population_pairs : pandas.DataFrame, optional
    Explicit unique ordered cell_type_a/cell_type_b pairs. Together with the
    catalog, these define the planned universe, including unavailable rows.
min_cells : int
    Positive population coverage threshold for component-screened estimates.
donor_id, pool_id : str, optional
    Biological individual and processing pool, independently of sample_id
    (the specimen or condition-specific aliquot) and sender/receiver roles.
separator : str
    Literal cell-type-pair separator. Cell-type labels cannot contain it.
expression_threshold : float, optional
    Upstream expression fraction threshold in [0, 1], retained as provenance.
    Means and pvalues alone cannot establish subunit or population coverage.
provenance : mapping, optional
    Additional finite JSON-compatible metadata, e.g. database/input hashes,
    species, input expression layer, upstream parameters or donor_id.
    Legacy donor_id/pool_id are accepted if matching explicit arguments,
    or used when those arguments are absent. Conflicts are rejected before
    coverage validation. Other explicit provenance fields cannot be replaced.

Returns
-------
dict
    schema_version, interactions (long DataFrame), population_coverage,
    provenance, and input_tables (copies of all supplied wide tables).
    Original metadata are retained. sender/receiver are resolved only by
    Ligand-Receptor directionality or unambiguous legacy receptor flags;
    unresolved rows remain present with nullable sender/receiver.

Notes
-----
CellPhoneDB permutation pvalues quantify cell-label specificity, not a
donor-level condition effect. A pvalue of 1 may indicate an expression
threshold failure. A numeric zero in means is retained and is not treated
as an absent population. Significant means have used both NA and zero
conventions upstream; neither is reinterpreted here as a measured absence.
v5 interaction scores use within-run scaling and are not calibrated across
separate runs. No inference about required complex subunits is made from
means or deconvoluted summaries. CellPhoneDB is not a dependency.
```

</details>

### `scgeo.get.communication_evidence`

Join source-qualified communication, receiver programs, and state effects.

```text
scgeo.get.communication_evidence(interactions, *, sample_contrasts, state_effects, programs, links)
```

[View implementation](../../scgeo/get/_communication_evidence.py)


<details>
<summary>Parameters, returns and usage notes</summary>

```text
Join source-qualified communication, receiver programs, and state effects.

This function validates identity and join cardinality. It computes no new
effect, significance test, combined score, or receptor-to-program inference.
All supplied interaction rows are retained, including unresolved direction,
unavailable measurements, and measured zeros.

Parameters
----------
interactions : pandas.DataFrame
    The long ``interactions`` table from ``cellphonedb_results``. Required
    columns are ``source_id``, ``sample_id``, ``condition``,
    ``id_cp_interaction``, ``cell_type_a``, ``cell_type_b``, ``sender``, and
    ``receiver``. The first six columns uniquely identify a row. Sender and
    receiver may be missing together for unresolved interactions. Identified
    biological samples are required; pooled results cannot be assigned
    artificial sample IDs to create replication. All input columns survive.
    When supplied, partner/gene/direction metadata must be consistent for
    each source and interaction ID, including missingness. Database versions
    must be consistent within a source. Method, method version, and
    normalization must be consistent within each source and contrast.
    Deliberate comparisons of different databases require separate source
    qualifiers; this function does not equate their interaction identifiers.
sample_contrasts : pandas.DataFrame
    Explicit sample membership with ``source_id``, ``sample_id``,
    ``condition``, ``contrast_id``, ``group0``, and ``group1``. Each source and
    sample identifies exactly one condition and may occur once in each of
    several contrasts. Condition labels must equal one declared group.
    Group definitions are consistent within each source and contrast.
    Optional columns, such as donor or paired-subject identity, are retained
    with a ``sample_`` prefix. No donor pairing or replication is inferred.
state_effects : pandas.DataFrame
    One row per ``source_id``, ``contrast_id``, ``state``, with
    ``representation``, ``evidence_source``, and ``evidence_status``.
    Other columns, such as effect, uncertainty, coverage, or result status,
    are retained with a ``geometry_`` prefix. If ``group0`` and ``group1``
    are supplied, both must agree with the sample roster. Different
    representations must be reported in separate calls or an explicit
    precomputed representation-sensitivity summary; their effects are not
    combined here.
programs : pandas.DataFrame
    One row per ``source_id``, ``sample_id``, ``condition``, ``state``, and
    ``program``, with ``evidence_source`` and ``evidence_status``. Additional
    columns, such as value, member coverage, or unavailable reason, receive
    a ``program_`` prefix. State names must use the same annotation as the
    resolved receiver. Missing program rows stay unavailable.
links : pandas.DataFrame
    Explicit candidate links with ``source_id``, ``contrast_id``,
    ``receiver``, ``id_cp_interaction``, ``program``, ``link_source``, and
    ``link_evidence_status``. One interaction may have several program links;
    each full key must be unique. Links apply to eligible incoming sender
    populations in that source/contrast. Use a clearly labeled cooccurrence
    source/status when no receptor-to-program prior exists. This function
    never invents a pathway relationship from a shared receiver label.

Returns
-------
pandas.DataFrame
    Interaction rows expanded only by declared contrast membership and
    explicit program links. Original communication values are unchanged.
    Added ``link_status``, ``program_join_status``, and
    ``geometry_join_status`` describe table availability, not biological
    support or statistical significance. ``attrs['audit']`` records row
    counts and roster samples with no imported interactions. No absent
    interaction is fabricated: supply explicit unavailable rows upstream
    when a planned population/interaction was not estimable. An absent row
    in a thresholded source must not be interpreted as zero expression.
    ``attrs['inference']`` states the interpretation boundary.

Notes
-----
Input keys and provenance are nonempty strings. Source qualifiers are
required even when sample names coincide across studies. CPDB cell-label
permutation p-values retain their original meaning; this join does not
turn them into donor-level or condition-comparison p-values. A joined prior
and an expression-derived program are not independent validation of a
displacement defined from the same RNA measurements.
```

</details>

### `scgeo.get.get_available_tables`

Public ScGeo helper; inspect the signature and source for supported arguments.

```text
scgeo.get.get_available_tables(adata, *, store_key: 'str' = 'shift') -> 'list[str]'
```

[View implementation](../../scgeo/get/_figure_tables.py)

### `scgeo.get.get_composition_table`

Public ScGeo helper; inspect the signature and source for supported arguments.

```text
scgeo.get.get_composition_table(adata, *, store_key: 'str' = 'shift') -> 'pd.DataFrame'
```

[View implementation](../../scgeo/get/_figure_tables.py)

### `scgeo.get.get_ood_summary`

Public ScGeo helper; inspect the signature and source for supported arguments.

```text
scgeo.get.get_ood_summary(adata, *, store_key: 'str' = 'shift') -> 'pd.DataFrame'
```

[View implementation](../../scgeo/get/_figure_tables.py)

### `scgeo.get.get_robustness_table`

Public ScGeo helper; inspect the signature and source for supported arguments.

```text
scgeo.get.get_robustness_table(adata, *, store_key: 'str' = 'shift') -> 'pd.DataFrame'
```

[View implementation](../../scgeo/get/_figure_tables.py)

### `scgeo.get.get_shift_summary`

Public ScGeo helper; inspect the signature and source for supported arguments.

```text
scgeo.get.get_shift_summary(adata, *, store_key: 'str' = 'shift') -> 'pd.DataFrame'
```

[View implementation](../../scgeo/get/_figure_tables.py)

### `scgeo.get.get_velocity_alignment_summary`

Public ScGeo helper; inspect the signature and source for supported arguments.

```text
scgeo.get.get_velocity_alignment_summary(adata, *, store_key: 'str' = 'shift') -> 'pd.DataFrame'
```

[View implementation](../../scgeo/get/_figure_tables.py)

### `scgeo.get.input_contract`

Inspect explicitly configured AnnData inputs without modifying or fitting them.

```text
scgeo.get.input_contract(adata, *, config)
```

[View implementation](../../scgeo/get/_input_contract.py)


<details>
<summary>Parameters, returns and usage notes</summary>

```text
Inspect explicitly configured AnnData inputs without modifying or fitting them.

Parameters
----------
adata : AnnData
    Only obs, obsm and uns are inspected; X, layers and raw are not read.
config : dict
    JSON-compatible configuration with purpose (descriptive/sample_inference),
    state_key, condition_key, group0, group1, sample_key (or None), reps (exact
    obsm keys), methods, min_cells and min_samples_per_condition. Optional
    design='independent', bootstrap_unit, k_values, embedding_key,
    representation_provenance, projected_velocity, paga and evidence are
    described in docs/JUPYTERHUB_PREFLIGHT.md. No keys or groups are inferred.

Returns
-------
dict
    JSON-safe checks, inventory and per-state coverage. ok means the requested
    input contract passed; excluded_states remain ineligible for sample-level
    interpretation. Eligibility is a coverage screen, not significance or a
    guarantee of biological independence. Provenance assertions are checked
    for consistency, not authenticated. No results are stored in adata.
```

</details>

### `scgeo.get.sample_centers`

Return a tidy copy of the stored biological sample centers.

```text
scgeo.get.sample_centers(adata_or_result, *, store_key='robust_shift', scope='auto')
```

[View implementation](../../scgeo/get/_sample_centers.py)

- Reads exact biological sample centers retained by updated sample-aware robust_shift runs. Coordinates are zero-based; cell counts are descriptive, not replicate weights.
- Old aggregate-only results raise an actionable error rather than reconstructing sample-level values.


<details>
<summary>Parameters, returns and usage notes</summary>

```text
Return a tidy copy of the stored biological sample centers.

Parameters
----------
adata_or_result
    AnnData with a stored robust-shift result, or that result dictionary.
    Old results without sample-center matrices are not recomputed silently.
store_key
    Key inside ``adata.uns['scgeo']``; ignored for a result dictionary.
scope
    ``'state'`` selects stratified results, ``'global'`` selects the global
    result, and ``'auto'`` selects states when available, otherwise global.

Returns
-------
pandas.DataFrame
    Columns ``scope``, ``state``, ``condition``, ``sample``, ``coordinate``,
    ``value``, ``cell_count``, ``representation``, and ``center``. Coordinates
    are zero-based. Each sample has one row per representation coordinate;
    ``cell_count`` is descriptive and must not be used as a replicate weight.
    The global state label is ``'__global__'``. Provenance is in ``attrs``.
```

</details>

### `scgeo.get.state_report`

Build a canonical state-level ScGeo report from stored analysis results.

```text
scgeo.get.state_report(
    adata,
    *,
    node_key=None,
    robust_shift_key: 'str' = 'robust_shift',
    representation_key: 'str' = 'representation_stability',
    local_geometry_key: 'str' = 'local_geometry_stability',
    local_k=None,
    pair_aggregation: 'str' = 'median',
    include_worst_case: 'bool' = True,
    comparison_label: 'Optional[str]' = None,
    condition_key: 'Optional[str]' = None,
    group0: 'Any' = None,
    group1: 'Any' = None,
    strict: 'bool' = False,
) -> 'pd.DataFrame'
```

[View implementation](../../scgeo/get/_state_report.py)

- Read-only: consumes existing adata.uns["scgeo"] results and returns a pandas DataFrame.
- The report combines displacement and rank summaries with `effect_status`, `stability_status`, `local_geometry_status`, `dynamics_status`, `coverage_status`, rule-based `reason_codes`, and a quantitative plain-language `summary`.
- Local geometry reporting records k values used, valid representation-pair counts, median summaries, worst-case summaries, and across-k variability when available.
- Metadata in `report.attrs` includes package version, source store keys, comparison identity, the effect representation from robust_shift, the representation ensemble, k values, sample key, center estimator, bootstrap unit, consensus rules, global diagnostics, representation diagnostics, warnings, and creation timestamp.
- State-graph summaries are kept as global diagnostics unless a stored analysis provides a genuinely state-specific transition-profile metric.
- Missing-data behavior: `strict=False` returns available columns with warnings; `strict=True` raises if requested storage objects are absent.


<details>
<summary>Parameters, returns and usage notes</summary>

```text
Build a canonical state-level ScGeo report from stored analysis results.

The report reuses existing ``adata.uns['scgeo']`` outputs from robust shift,
representation stability, and local-geometry stability. It does not
recompute displacement, bootstrap, rank, neighborhood, or velocity metrics.

With ``strict=False``, missing modules add warnings and leave unavailable
columns as missing values. With ``strict=True``, each requested storage
object must exist.
```

</details>

### `scgeo.get.table`

Return tidy table from adata.uns[store_key][kind].

```text
scgeo.get.table(
    adata,
    store_key: 'str' = 'scgeo',
    kind: 'str' = 'shift',
    level: 'str' = 'global',
) -> 'pd.DataFrame'
```

[View implementation](../../scgeo/get/_table.py)


<details>
<summary>Parameters, returns and usage notes</summary>

```text
Return tidy table from adata.uns[store_key][kind].

Conventions:
  - shift-like objects: expect keys: ["global"] and optionally ["by"], ["samples"].
  - paga_composition_stats: expects obj["table"] as a DataFrame-like.
  - map_query_to_ref: expects obj["global"] and either obj["per_label_dict"] or obj["per_label"].
```

</details>

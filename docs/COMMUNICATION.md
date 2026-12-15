# Connect state changes to candidate communication

The development APIs `scgeo.get.cellphonedb_results` and
`scgeo.get.communication_evidence` connect externally generated CellPhoneDB
tables to explicit receiver-program evidence and existing scGeo state effects.
They validate identifiers and preserve evidence definitions. They do not run
CellPhoneDB, fit a regulatory network, or compute a combined significance score.
CellPhoneDB is **not a core scGeo dependency**.

Use [robust displacement and molecular explanation](EXPLAIN_SHIFT.md) to obtain
the geometry and program evidence first. A feature contribution requires the
actual expression matrix, ordered features, transformation, and verified affine
map used by `explain_shift`. A display embedding alone does not supply that map.

The companion application is being developed on the
[`feature/regulatory-communication-20261215` branch](https://github.com/liuifrec/scgeo-notebooks/tree/feature/regulatory-communication-20261215/notebooks/applications/regulatory_communication).
Its [planned main-branch location](https://github.com/liuifrec/scgeo-notebooks/tree/main/notebooks/applications/regulatory_communication)
becomes available after the companion change is merged. This API guide makes no
claim that a public biological analysis has been executed or validated.

## 1. Import one externally generated run

Signature:

```text
sg.get.cellphonedb_results(
    means, *, source_id, sample_id, condition, method, method_version,
    database_version, normalization, pvalues=None, significant_means=None,
    interaction_scores=None, population_coverage=None, separator="|",
    expression_threshold=None, provenance=None,
)
```

Inputs may be DataFrames or local TSV/CSV paths. `means` requires
`id_cp_interaction`, `interacting_pair`, `partner_a`, `partner_b`, and
cell-type-pair columns. Optional result tables must contain exactly the same
interaction IDs and pair columns; order may differ. Conflicting metadata,
duplicate IDs, ambiguous pair labels, and invalid numeric values are rejected.

This illustrative call assumes the files and run metadata have already been
created by an external workflow:

```python
import json
import pandas as pd
import scgeo as sg

# Record these assertions from the actual upstream run, including input hashes.
run = json.load(open("sample01/run_metadata.json"))
result = sg.get.cellphonedb_results(
    "sample01/means.txt",
    pvalues="sample01/pvalues.txt",
    source_id="public_study",
    sample_id="sample01",
    condition="control",
    method="statistical_analysis",
    method_version=run["method_version"],
    database_version=run["database_version"],
    normalization=run["normalization"],
    expression_threshold=run["expression_threshold"],
    population_coverage=pd.read_csv("sample01/population_coverage.csv"),
    provenance={"database_sha256": run["database_sha256"]},
)
interactions = result["interactions"]
```

Supported methods are `analysis` (`simple_analysis` is an alias),
`statistical_analysis`, and `degs_analysis`. Supply `pvalues` only for the
statistical method. Use `sample_id=None` for a genuinely pooled or unidentified
input; that import remains descriptive and cannot enter the sample-aware join.

The result contains `interactions`, `population_coverage`, `provenance`,
`input_tables`, and `schema_version`. The long table retains original metadata,
method/version/database/normalization, sample context, original A/B identities,
resolved sender/receiver when available, and the four distinct numeric columns
`mean`, `pvalue`, `significant_mean`, and `interaction_score`. Keep the full
per-run provenance dictionaries when concatenating samples: DataFrame attributes
may be dropped by concatenation. File inputs receive SHA-256 receipts; supplied
version strings and normalization descriptions are recorded assertions.

### Direction and score semantics

In `A|B`, cell type A supplies `partner_a` and B supplies `partner_b`.
The importer resolves ligand-to-receptor direction only from explicit
`Ligand-Receptor` metadata or unambiguous legacy receptor flags. Other entries
retain nullable `sender`/`receiver` and `direction_status="unresolved"`.
It never splits an interaction name to infer its molecules.

CellPhoneDB's permutation p-value concerns **cell-label specificity**; it is not
a donor-level condition test. A p-value of one can also mark threshold failure.
The v5 interaction score uses within-run scaling, so scores from independent
runs are not automatically comparable. `significant_mean` preserves upstream
missing/zero conventions and does not replace `mean` as an expression summary.
See the [official result and method documentation](https://cellphonedb.readthedocs.io/en/stable/RESULTS-DOCUMENTATION.html)
and [upstream implementation](https://github.com/ventolab/CellphoneDB).

### Population and molecular coverage

The optional coverage table uses one row per `cell_type`:

| `measurement_status` | `n_cells` | Meaning |
|---|---:|---|
| `observed` | Positive integer | Population sampled; this alone does not establish adequate coverage |
| `absent` | 0 | Observed population count is zero; within-population estimates are unavailable |
| `unmeasured` | Missing | Population count or measurement is unavailable |

Unlisted populations retain unknown coverage. Optional source/sample/condition
fields must match the run. A finite interaction estimate for an explicitly absent
or unmeasured population raises an error. Measured numerical zeros remain zeros;
unavailable estimates remain missing. Extra absent populations stay in the
coverage table without fabricated interaction rows.

The importer leaves `molecular_coverage_status="not_assessed"`. An application
must retain the database's required component identities and calculate measured
RNA support for each ligand/receptor subunit in each eligible sample/population.
Do not derive complete subunit coverage from a finite CPDB mean or relabel an
aggregate complex minimum as an individual gene measurement. Record minimum cell
counts, gene detection rules, identifier mapping, and any species conversion.

## 2. Join explicit evidence tables

```python
evidence = sg.get.communication_evidence(
    interactions,
    sample_contrasts=sample_contrasts,
    state_effects=state_effects,
    programs=programs,
    links=links,
)
evidence.to_csv("integrated_evidence.csv", index=False)
```

Each table has a separate purpose. Identifiers and provenance fields are nonempty
strings; use the exact same source-qualified sample and state annotation.

| Table | Unique row key | Other required fields |
|---|---|---|
| `interactions` | `source_id`, `sample_id`, `condition`, `id_cp_interaction`, `cell_type_a`, `cell_type_b` | `sender`, `receiver`; both may be missing for unresolved direction |
| `sample_contrasts` | `source_id`, `sample_id`, `contrast_id` | `condition`, `group0`, `group1` |
| `state_effects` | `source_id`, `contrast_id`, `state` | `representation`, `evidence_source`, `evidence_status` |
| `programs` | `source_id`, `sample_id`, `condition`, `state`, `program` | `evidence_source`, `evidence_status` |
| `links` | `source_id`, `contrast_id`, `receiver`, `id_cp_interaction`, `program` | `link_source`, `link_evidence_status` |

Add effect estimates, uncertainty, state coverage, and result status to
`state_effects`; these become `geometry_*` columns. Add sample program values,
member coverage, and unavailable reasons to `programs`; these become
`program_*` columns. Optional roster fields become `sample_*`. If state effects
include `group0` and `group1`, both must match the roster. An individual sample
may belong to several explicitly declared contrasts but cannot change its
condition or donor identity between them.

`links` is an explicit association table. A database receptor-to-TF prior and a
program merely observed in the same receiver require different evidence labels.
For the latter, use a source and status that state `cooccurrence`; a matching
receiver name never creates a mechanistic link automatically. Links apply to
incoming sender populations for that interaction and receiver. Keep the source
table when selecting a smaller sender-specific candidate list.

The output retains every imported interaction. It expands rows only for declared
contrast membership and explicit program links. Separate `link_status`,
`program_join_status`, and `geometry_join_status` describe **join availability**,
not significance or biological support. Missing programs and geometry retain
missing values. `evidence.attrs["audit"]` reports row expansion and roster samples
without imported interactions. Export this audit and input provenance alongside
CSV because CSV does not preserve DataFrame attributes.

No absent interaction row is invented. If an expected population/interaction
cannot be estimated, retain its explicit unavailable record and reason upstream.
An absent row in thresholded output must not become a zero-strength interaction.
Use a consistent database, molecular definitions, normalization, and annotation
across samples before comparing values.

The join enforces consistency of any supplied partner/gene/direction metadata
within each `source_id` and `id_cp_interaction`, including missing annotations.
It rejects mixed `database_version` values within a source and mixed `method`,
`method_version`, or `normalization` values within a source/contrast. Deliberate
analyses using different databases require distinct source qualifiers and their
own explicit links; an equal interaction ID does not establish cross-database
identity. These checks validate supplied metadata, not the truth of a caller's
normalization or version assertions.

## Interpretation and reproducibility

Run external CellPhoneDB using its [official tutorials](https://github.com/ventolab/CellphoneDB/tree/master/notebooks),
then import its outputs. Preserve the environment, database/input hashes, seed,
method settings, feature universe, and population coverage. External execution
remains optional for ordinary scGeo installation.

Condition or longitudinal comparisons require independently designed sample-level
summaries or upstream models that retain donor pairing and relevant covariates.
This join adds no such test and does not treat cells as biological replicates.
Keep composition, within-state expression, regulatory priors, and communication
candidates separately inspectable. Expression-linked geometry and programs from
the same RNA are shared evidence. Public-reference signals remain reference
hypotheses for independent specimens; inferred gene activity or transferred
expression is not measured RNA. Candidate molecular compatibility establishes
neither signaling activity nor causality.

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
[`feature/regulatory-communication-20261215` branch](https://github.com/liuifrec/scgeo-notebooks/tree/48a05f4ec53ea2998c6d5501d448c88e710d93a8/notebooks/applications/regulatory_communication).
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
    expression_threshold=None, provenance=None, interaction_catalog=None,
    components=None, expression=None, population_pairs=None, min_cells=1,
    donor_id=None, pool_id=None,
)
```

Inputs may be DataFrames or local TSV/CSV paths. `means` requires
`id_cp_interaction`, `interacting_pair`, `partner_a`, `partner_b`, and
cell-type-pair columns. Optional result tables must contain exactly the same
interaction IDs and pair columns; order may differ. Conflicting metadata,
duplicate IDs, ambiguous pair labels, and invalid numeric values are rejected.
Categorical labels (including unused categories and different molecular-partner
vocabularies) are normalized on private working copies; original input tables
retain their values and dtypes. A header-only native table without pair columns
is accepted only with a nonempty explicit catalog and valid planned population
pairs. Planned unavailable scores stay missing. Native measurements contradicting
absent/unmeasured populations are rejected before any requested pair selection.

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

The result contains `interactions`, `population_coverage`, `components`,
`provenance`, `input_tables`, and `schema_version`. The long table retains original metadata,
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

Without explicit `components` and `expression`, the importer leaves
`molecular_coverage_status="not_assessed"`. Supplying both enables the declared
component coverage screen, with separate ligand/sender and receptor/receiver
support and a coverage-screened `estimate`; the raw `mean` remains unchanged.
An application must retain the database's complete required component identities
and supply measured RNA support for each subunit in each sample/population.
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

## Reconciled importer and explicit roles

`get.cellphonedb_results` is the canonical parser. `get.cellphonedb` is the
compatibility adapter for the earlier explicit-coverage interface; it delegates
all score parsing, alignment, catalog completion, direction and coverage to that
parser. `get.communication_evidence` remains a read-only **sample-level** join.
Contrast summaries must use a separately validated application-level join, after
sample/donor summaries have been computed once, before expansion over programs.

The earlier public signature is retained:

```text
sg.get.cellphonedb(
    means, *, catalog, components, populations, expression, context,
    provenance, pvalues=None, pairs=None, min_cells=20,
    expression_threshold=0.1, separator="|",
)
```

The canonical defaults remain descriptive (`min_cells=1`, no molecular screen
unless explicitly supplied); the adapter retains its earlier coverage defaults.
Choose thresholds explicitly when comparing applications. The adapter accepts
the original p-value argument; callers needing significant means or interaction
scores use the canonical API with its separate arguments and return columns.

| Earlier `get.cellphonedb` field/argument | Canonical field/argument |
|---|---|
| `context.dataset_id` | `source_id` |
| `context.sample_id`, `condition` | `sample_id`, `condition` |
| explicit `context.donor_id`, `pool_id` | `donor_id`, `pool_id` |
| `context.biological_unit` | retained supplied metadata, never inferred as a sender |
| `catalog`, `populations`, `pairs` | `interaction_catalog`, `population_coverage`, `population_pairs` |
| `components`, `expression` | same explicit complete membership and measurements |
| `method1`, `method2`, `method3` | `analysis`, `statistical_analysis`, `degs_analysis` |
| `cpdb_mean`, `specificity_pvalue`, `pair`, `direction` | `mean`, `pvalue`, `cell_type_pair`, `direction_status` |
| `estimate` | coverage-screened upstream mean; unavailable stays NA |
| result `metadata`, `populations` | compatibility views of `provenance`, `population_coverage` |

The canonical dictionary also retains original `input_tables`, component support
and the normalized `interactions` table. Means, p-values, significant means and
interaction scores remain separate. Optional catalog completion adds planned
unavailable rows, never zero scores. DataFrame receipts include a CSV-encoded
SHA-256; file receipts hash original bytes. All inputs are copied. CellPhoneDB
remains optional and is never executed by these APIs.

The compatibility `metadata.source_sha256` keeps `catalog` and `pairs` aliases
alongside `interaction_catalog` and `population_pairs`; `estimate_meaning` and
`limitations` retain the original interpretation fields. A/B component-count,
state and support-status output names are reserved: native metadata using these
names is rejected rather than silently overwritten.

`source_id` qualifies the dataset; `sample_id` identifies one specimen or one
condition-specific aliquot; `donor_id` identifies the biological individual.
A biological donor may supply both communicating populations. For paired designs,
use different sample IDs for the two aliquots and repeat the biological donor ID.
Keep processing `pool_id` separate. The same source/sample cannot change condition
or biological donor in an evidence join.
For compatibility, `provenance.donor_id` and `provenance.pool_id` supply those
identities when the corresponding explicit arguments are absent. Matching
nonmissing identities are accepted; conflicts are rejected before coverage
validation. Missing values cannot replace a known identity. `biological_unit`
is not automatically reinterpreted as a donor, sample or communication role.

For an explicit v5 `Ligand-Receptor` annotation, partner A is the ligand and its
population is the **sender**; partner B is the receptor and its population is the
**receiver**, irrespective of general receptor flags. Native fields are retained;
missing annotations can be enriched by stable interaction ID from the exact
pinned `interaction_catalog`. Record that database's SHA-256. `directionality_source`
distinguishes native versus catalog metadata. Only absent directionality permits
the documented unequal-receptor-flag legacy fallback. Explicit unsupported
categories remain unresolved, with unavailable normalized roles. This corrects
the earlier local flags-only behavior; old direction-dependent results require
new versioned downstream execution, not relabeling old artifacts.

`ligand_partner`/`receptor_partner` are explicit molecular names;
`sender_partner`/`receiver_partner` remain equivalent compatibility fields.
`sender`/`receiver` are population names, and raw `partner_a`, `partner_b`,
`cell_type_a`, `cell_type_b` remain intact. Complex names are never split to infer
membership. Required components are supplied separately. `sender_n_cells`,
`receiver_n_cells`, their population statuses, and ligand/receptor subunit counts,
detection fractions and exclusion statuses are separate. Receptor expression in
a sender cannot support an unmeasured receptor in the receiver. Eligibility
requires the declared population count threshold, every required component's
finite expression and detection fraction strictly above the upstream threshold,
a returned upstream mean and resolved direction. Unknown population coverage,
unmeasured expression, absent populations and observed zeros remain distinct.

An ordered sender A → receiver B row is distinct from B → A. No reverse row is
invented. Explicit same-population pairs carry `population_pair_type='same-population'`;
this does not establish autocrine signaling in individual cells. These are
ligand-expressing senders: secretion/contact annotations remain database metadata.
Receiver programs and geometry join on receiver identity, never on sender identity.
A receptor-to-TF prior is database evidence, not measured TF activity or signaling.
Specificity p-values remain cell-label permutation results, not donor-condition tests.

The two public examples are kept separately in the companion repository:
[GSE211713](https://github.com/liuifrec/scgeo-notebooks/tree/48a05f4ec53ea2998c6d5501d448c88e710d93a8/notebooks/applications/regulatory_communication)
uses independent mice and strict orthology; GSE96583 uses condition-specific
aliquots and paired biological donors. Local reconciliation artifacts and source
commits must be reviewed before publication; an unpublished commit is not an
installable GitHub pin and has not passed remote CI.

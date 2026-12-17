# Connect state changes to candidate communication

[Overview](OVERVIEW.md) · [Install from source](INSTALLATION.md#development-installation) · [Development API](api_reference.md) · [Executed examples](#executed-examples)

**Development source required.** The [source installation](INSTALLATION.md#development-installation)
includes these APIs. The PyPI and Bioconda 0.2.1 releases lack them, even
though the development code reports the same version. Record the Git commit.

`scgeo.get.cellphonedb_results` imports tables from an external CellPhoneDB
run. `scgeo.get.communication_evidence` joins incoming interactions to
receiver programs and ScGeo state effects for each sample. The two functions
preserve the original evidence and its source. Neither runs CellPhoneDB,
fits a regulatory network, nor computes a combined significance score.

Use [robust displacement and molecular explanation](EXPLAIN_SHIFT.md) to obtain
the geometry and program evidence first. A feature contribution requires the
actual expression matrix, ordered features, transformation, and verified affine
map used by `explain_shift`. A display embedding alone does not supply that map.

## Executed examples

| Notebook | Biological comparison | Interpretation |
| --- | --- | --- |
| [GSE96583 · human donors](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/regulatory_communication/gse96583/review_closeout_v3/application.executed.ipynb) | Eight donors each contributed a control aliquot and a second aliquot exposed to IFN-β for six hours. | Retain donor pairing. Sequencing pool and condition are confounded. |
| [GSE211713 · mouse lung](https://github.com/liuifrec/scgeo-notebooks/blob/main/notebooks/applications/results/gse211713/communication_closeout_v3/application.executed.ipynb) | Five control mice and four independent mice sampled 4–5 months after 17 Gy irradiation. | Check one-to-one orthology and measured RNA for every required subunit before comparing mice. |

Both examples identify candidate interactions. A shared receiver state alone
cannot establish signaling or causal regulation. The [companion analysis record](https://github.com/liuifrec/scgeo-notebooks/blob/main/RECONCILIATION_CLOSEOUT.md)
documents coverage thresholds and sensitivity to mouse preprocessing.

## 1. Import one externally generated run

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
interaction IDs and pair columns in any order. Conflicting metadata,
duplicate IDs, ambiguous pair labels, and invalid numeric values are rejected.
Categorical labels (including unused categories and different molecular-partner
vocabularies) are normalized on private working copies. Original input tables
retain their values and dtypes. A header-only native table without pair columns
is accepted only with a nonempty explicit catalog and valid planned population
pairs. Planned unavailable scores stay missing. Native measurements contradicting
absent/unmeasured populations are rejected before any requested pair selection.

This example assumes an external workflow has already created the files
and run metadata.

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
input. That import remains descriptive and cannot enter the sample-aware join.

The result contains `interactions`, `population_coverage`, `components`,
`provenance`, `input_tables`, and `schema_version`. The long table retains original metadata,
method/version/database/normalization, sample context, original A/B identities,
resolved sender/receiver when available, and the four distinct numeric columns
`mean`, `pvalue`, `significant_mean`, and `interaction_score`. Keep the full
per-run provenance dictionaries because concatenation may drop DataFrame
attributes. File inputs receive SHA-256 receipts. Supplied
version strings and normalization descriptions are recorded assertions.

### Direction and score semantics

In `A|B`, cell type A supplies `partner_a` and B supplies `partner_b`.
The importer resolves ligand-to-receptor direction only from explicit
`Ligand-Receptor` metadata or unambiguous legacy receptor flags. Other entries
retain nullable `sender`/`receiver` and `direction_status="unresolved"`.
It never splits an interaction name to infer its molecules.

CellPhoneDB's permutation p-value concerns **cell-label specificity**.
Testing a condition effect across donors requires a separate analysis.
A p-value of one can also mark threshold failure.
The v5 interaction score uses within-run scaling, so scores from independent
runs are not automatically comparable. `significant_mean` preserves upstream
missing/zero conventions and does not replace `mean` as an expression summary.
See the [official result and method documentation](https://cellphonedb.readthedocs.io/en/stable/RESULTS-DOCUMENTATION.html)
and [upstream implementation](https://github.com/ventolab/CellphoneDB).

### Population and molecular coverage

The optional coverage table uses one row per `cell_type`.

| `measurement_status` | `n_cells` | Meaning |
|---|---:|---|
| `observed` | Positive integer | Population sampled. Check whether the count meets the coverage threshold. |
| `absent` | 0 | Zero cells observed. Within-population estimates are unavailable. |
| `unmeasured` | Missing | Population count or measurement is unavailable |

Unlisted populations retain unknown coverage. Optional source/sample/condition
fields must match the run. A finite interaction estimate for an explicitly absent
or unmeasured population raises an error. Measured numerical zeros remain zeros.
Unavailable estimates remain missing. Extra absent populations stay in the
coverage table without fabricated interaction rows.

Without explicit `components` and `expression`, the importer leaves
`molecular_coverage_status="not_assessed"`. Supplying both enables the declared
component coverage screen, with separate ligand/sender and receptor/receiver
support and a coverage-screened `estimate`. The raw `mean` remains unchanged.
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
strings. Use the exact same source-qualified sample and state annotation.

| Table | Unique row key | Other required fields |
|---|---|---|
| `interactions` | `source_id`, `sample_id`, `condition`, `id_cp_interaction`, `cell_type_a`, `cell_type_b` | `sender`, `receiver` (both may be missing for unresolved direction) |
| `sample_contrasts` | `source_id`, `sample_id`, `contrast_id` | `condition`, `group0`, `group1` |
| `state_effects` | `source_id`, `contrast_id`, `state` | `representation`, `evidence_source`, `evidence_status` |
| `programs` | `source_id`, `sample_id`, `condition`, `state`, `program` | `evidence_source`, `evidence_status` |
| `links` | `source_id`, `contrast_id`, `receiver`, `id_cp_interaction`, `program` | `link_source`, `link_evidence_status` |

Add effect estimates, uncertainty, state coverage, and result status to
`state_effects`. These become `geometry_*` columns. Add sample program values,
member coverage, and unavailable reasons to `programs`. These become
`program_*` columns. Optional roster fields become `sample_*`. If state effects
include `group0` and `group1`, both must match the roster. An individual sample
may belong to several explicitly declared contrasts but cannot change its
condition or donor identity between them.

`links` is an explicit association table. A database receptor-to-TF prior and a
program merely observed in the same receiver require different evidence labels.
For the latter, use a source and status that state `cooccurrence`. A matching
receiver name alone cannot establish a mechanistic link. Links apply to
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
own explicit links. An equal interaction ID does not establish cross-database
identity. These checks validate supplied metadata, not the truth of a caller's
normalization or version assertions.

## Interpretation and reproducibility

Run external CellPhoneDB using its [official tutorials](https://github.com/ventolab/CellphoneDB/tree/master/notebooks),
then import its outputs. Preserve the environment, database/input hashes, seed,
method settings, feature universe, and population coverage. External execution
remains optional for ordinary ScGeo installation.

Condition or longitudinal comparisons require independently designed sample-level
summaries or upstream models that retain donor pairing and relevant covariates.
This join adds no such test and does not treat cells as biological replicates.
Keep composition, within-state expression, regulatory priors, and communication
candidates separately inspectable. Expression-linked geometry and programs from
the same RNA are shared evidence. Public-reference signals remain reference
hypotheses for independent specimens. Distinguish inferred gene activity and
transferred expression from measured RNA. Candidate molecular compatibility establishes
neither signaling activity nor causality.

## Reconciled importer and explicit roles

`get.cellphonedb_results` is the canonical parser. `get.cellphonedb` is the
compatibility adapter for the earlier explicit-coverage interface. It delegates
all score parsing, alignment, catalog completion, direction and coverage to that
parser. `get.communication_evidence` remains a read-only **sample-level** join.
Contrast summaries must use a separately validated application-level join, after
sample/donor summaries have been computed once, before expansion over programs.

The adapter retains the earlier signature.

```text
sg.get.cellphonedb(
    means, *, catalog, components, populations, expression, context,
    provenance, pvalues=None, pairs=None, min_cells=20,
    expression_threshold=0.1, separator="|",
)
```

The canonical defaults remain descriptive (`min_cells=1`, no molecular screen
unless explicitly supplied). The adapter retains its earlier coverage defaults.
Choose thresholds explicitly when comparing applications. The adapter accepts
the original p-value argument. For significant means or interaction scores,
use the canonical API with its separate arguments and return columns.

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
| `estimate` | coverage-screened upstream mean (NA when unavailable) |
| result `metadata`, `populations` | compatibility views of `provenance`, `population_coverage` |

The canonical dictionary also retains original `input_tables`, component support
and the normalized `interactions` table. Means, p-values, significant means and
interaction scores remain separate. Optional catalog completion adds planned
unavailable rows, never zero scores. DataFrame receipts include a CSV-encoded
SHA-256. File receipts hash original bytes. All inputs are copied. CellPhoneDB
remains optional and is never executed by these APIs.

The compatibility `metadata.source_sha256` keeps `catalog` and `pairs` aliases
alongside `interaction_catalog` and `population_pairs`. Both `estimate_meaning` and
`limitations` retain the original interpretation fields. A/B component-count,
state and support-status output names are reserved. The importer rejects
native metadata that uses these names.

`source_id` qualifies the dataset. Use `sample_id` for one specimen or one
condition-specific aliquot and `donor_id` for the biological individual.
A biological donor may supply both communicating populations. For paired designs,
use different sample IDs for the two aliquots and repeat the biological donor ID.
Keep processing `pool_id` separate. The same source/sample cannot change condition
or biological donor in an evidence join.
For compatibility, `provenance.donor_id` and `provenance.pool_id` supply those
identities when the corresponding explicit arguments are absent. Matching
nonmissing identities are accepted. Conflicts are rejected before coverage
validation. Missing values cannot replace a known identity. `biological_unit`
is not automatically reinterpreted as a donor, sample or communication role.

For an explicit v5 `Ligand-Receptor` annotation, partner A is the ligand and its
population is the **sender**. Partner B is the receptor and its population is the
**receiver**, irrespective of general receptor flags. Native fields are retained.
Missing annotations can be enriched by stable interaction ID from the exact
pinned `interaction_catalog`. Record that database's SHA-256. `directionality_source`
distinguishes native versus catalog metadata. Only absent directionality permits
the documented unequal-receptor-flag legacy fallback. Explicit unsupported
categories remain unresolved, with unavailable normalized roles. This corrects
the earlier local flags-only behavior. Rerun direction-dependent analyses with
the corrected roles and preserve the original outputs separately.

`ligand_partner`/`receptor_partner` are explicit molecular names.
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
invented. Explicit same-population pairs carry `population_pair_type='same-population'`.
This does not establish autocrine signaling in individual cells. Sender
identity reflects ligand expression. Secretion and contact annotations come
from the database.
Receiver programs and geometry join on receiver identity, never on sender identity.
A receptor-to-TF prior is database evidence, not measured TF activity or signaling.
Specificity p-values remain cell-label permutation results, not donor-condition tests.

[Return to the executed examples](#executed-examples)

"""Import CellPhoneDB tables without executing CellPhoneDB or inventing evidence."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


_IDENTITY = ("id_cp_interaction", "interacting_pair", "partner_a", "partner_b")
_BOOL_COLUMNS = {"receptor_a", "receptor_b", "secreted", "is_integrin", "isIntegrin",
                 "secreted_a", "secreted_b", "transmembrane_a", "transmembrane_b", "is_ppi"}
_SCORES = {"means": "mean", "pvalues": "pvalue", "significant_means": "significant_mean",
           "interaction_scores": "interaction_score"}
_ADDED_COLUMNS = {
    "source_id", "sample_id", "condition", "method", "method_version", "database_version",
    "normalization", "cell_type_pair", "cell_type_a", "cell_type_b",
    "mean", "pvalue", "significant_mean", "interaction_score", "direction_status",
    "direction_basis", "sender", "receiver", "sender_partner", "receiver_partner",
    "population_status_a", "population_status_b", "n_cells_a", "n_cells_b",
    "coverage_status", "molecular_coverage_status", "mean_status", "donor_id", "pool_id",
    "ligand_partner", "receptor_partner", "population_pair_type", "directionality_source",
    "estimate", "status", "interaction_eligible",
}

_ADDED_COLUMNS.update(f"{role}_{suffix}" for role in ("sender", "receiver", "ligand", "receptor")
                      for suffix in ("n_cells", "population_status", "state_id", "n_required_subunits",
                                     "n_measured_subunits", "n_supported_subunits", "min_expression_fraction",
                                     "subunit_status", "secreted", "transmembrane"))
_ADDED_COLUMNS.update(f"{name}_{side}" for side in ("a", "b") for name in (
    "required_subunits", "measured_subunits", "supported_subunits", "min_fraction",
    "state_id", "support_status"))


def _is_missing(value):
    if isinstance(value, str):
        return value == ""
    if value is None or value is pd.NA:
        return True
    missing = pd.isna(value)
    if not isinstance(missing, (bool, np.bool_)):
        raise ValueError("Table entries must be scalar values.")
    return bool(missing)


def _label(value, name):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a nonempty string without surrounding whitespace.")
    return value


def _read_table(value, name):
    if isinstance(value, pd.DataFrame):
        table = value.copy(deep=True)
        receipt = {"kind": "dataframe", "sha256": hashlib.sha256(
            table.to_csv(index=False).encode()).hexdigest(), "hash_encoding": "pandas CSV UTF-8, index=False"}
    elif isinstance(value, (str, Path)):
        path = Path(value)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            first_line = stream.readline()
            delimiter = "\t" if "\t" in first_line else ","
            stream.seek(0)
            header = next(csv.reader(stream, delimiter=delimiter), [])
        if len(header) != len(set(header)):
            raise ValueError(f"{name} contains duplicate column names.")
        # Do not reinterpret a genuine identifier such as NA as a missing value.
        table = pd.read_csv(path, sep=delimiter, dtype=str, keep_default_na=False,
                            na_values=[""], encoding="utf-8-sig")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        receipt = {"kind": "file", "path": str(path.resolve()), "sha256": digest.hexdigest()}
    else:
        raise TypeError(f"{name} must be a pandas DataFrame or a local TSV/CSV path.")
    if not table.columns.is_unique:
        raise ValueError(f"{name} contains duplicate column names.")
    for column in table.columns:
        _label(column, f"{name} column name")
    receipt.update(n_rows=len(table), n_columns=len(table.columns))
    return table, receipt


def _provenance_identities(provenance, donor_id, pool_id):
    """Resolve legacy identity assertions without changing caller provenance."""
    if provenance is None:
        extra = {}
    else:
        if not isinstance(provenance, Mapping):
            raise TypeError("provenance must be a finite JSON-compatible mapping.")
        try:
            extra = json.loads(json.dumps(dict(provenance), allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("provenance must be finite and JSON-compatible.") from exc
    resolved = []
    for name, explicit in (("donor_id", donor_id), ("pool_id", pool_id)):
        legacy = extra.pop(name, None)
        for value in (explicit, legacy):
            if value is not None:
                _label(value, name)
        if explicit is not None and legacy is not None and explicit != legacy:
            raise ValueError(f"provenance contains conflicting {name}.")
        resolved.append(explicit if explicit is not None else legacy)
    return resolved[0], resolved[1], extra


def _boolean(value, name):
    if _is_missing(value):
        return pd.NA
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError(f"{name} must contain true/false booleans or missing values; got {value!r}.")


def _numeric(values, name, *, upper=None):
    def clean(value):
        if isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
            raise ValueError(f"{name} must be real numeric values, not boolean or complex.")
        if _is_missing(value) or (isinstance(value, str) and value.lower() == "nan"):
            return np.nan
        return value

    try:
        result = pd.to_numeric(values.map(clean), errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain real numeric values or missing values.") from exc
    known = result.dropna()
    if not np.isfinite(known).all() or (known < 0).any() or (upper is not None and (known > upper).any()):
        bounds = "nonnegative and finite" if upper is None else f"finite and between 0 and {upper}"
        raise ValueError(f"{name} values must be {bounds}; missing values are retained.")
    return result


def _prepare_table(table, name, separator, *, require_identity, require_pairs=True):
    required = (set(_IDENTITY) if require_identity is True else
                {"id_cp_interaction", "partner_a", "partner_b"} if require_identity == "catalog" else
                {"id_cp_interaction"})
    if not required <= set(table.columns):
        raise ValueError(f"{name} is missing required columns: {sorted(required - set(table.columns))}.")
    pairs, metadata = [], []
    for column in table.columns:
        if separator in column:
            labels = column.split(separator)
            if len(labels) != 2:
                raise ValueError(f"Ambiguous cell-type pair column {column!r}; labels cannot contain separator.")
            for label in labels:
                _label(label, "Cell-type label")
            pairs.append(column)
        else:
            metadata.append(column)
    if require_pairs and not pairs:
        raise ValueError(f"{name} has no cell-type pair columns using separator {separator!r}.")
    reserved = set(metadata) & _ADDED_COLUMNS
    if reserved:
        raise ValueError(f"{name} has reserved output column names: {sorted(reserved)}.")
    table = table.copy(deep=True)
    # Native and catalog vocabularies can differ after an AnnData categorical
    # roundtrip. Normalize only this working copy; raw input tables stay intact.
    for column in table:
        if isinstance(table[column].dtype, pd.CategoricalDtype):
            table[column] = table[column].astype(object)
    for value in table["id_cp_interaction"]:
        _label(value, f"{name} id_cp_interaction")
    if table["id_cp_interaction"].duplicated().any():
        raise ValueError(f"{name} contains duplicate id_cp_interaction values.")
    for column in metadata:
        if column in _BOOL_COLUMNS:
            table[column] = pd.array([_boolean(x, f"{name}.{column}") for x in table[column]], dtype="boolean")
        elif column == "rank":
            table[column] = _numeric(table[column], f"{name}.rank", upper=1)
        else:
            table[column] = table[column].map(lambda x: pd.NA if _is_missing(x) else x)
            for value in table[column].dropna():
                if isinstance(value, (float, np.floating, complex, np.complexfloating)) and not np.isfinite(value):
                    raise ValueError(f"{name}.{column} contains a nonfinite metadata value.")
        if column in required:
            for value in table[column]:
                _label(value, f"{name}.{column}")
        if column in {"partner_a", "partner_b"}:
            for value in table[column]:
                prefix, marker, identifier = value.partition(":")
                if marker != ":" or prefix not in {"simple", "complex"} or not identifier.strip():
                    raise ValueError(f"{name}.{column} must use simple: or complex: partner identifiers.")
    for column in pairs:
        table[column] = _numeric(table[column], f"{name}.{column}", upper=1 if name == "pvalues" else None)
    return table.set_index("id_cp_interaction", drop=False), pairs, metadata


def _same(left, right):
    missing_left, missing_right = _is_missing(left), _is_missing(right)
    return missing_left and missing_right if missing_left or missing_right else bool(left == right)


def _coverage(value, source_id, sample_id, condition):
    if value is None:
        return pd.DataFrame(columns=["cell_type", "n_cells", "measurement_status"]), None, None
    raw, receipt = _read_table(value, "population_coverage")
    coverage = raw.copy(deep=True)
    required = {"cell_type", "n_cells", "measurement_status"}
    if not required <= set(coverage.columns):
        raise ValueError(f"population_coverage requires columns {sorted(required)}.")
    for name, expected in (("source_id", source_id), ("sample_id", sample_id), ("condition", condition)):
        if name in coverage and not all(_same(x, expected) for x in coverage[name]):
            raise ValueError(f"population_coverage contains conflicting {name} values.")
    for value in coverage["cell_type"]:
        _label(value, "population_coverage.cell_type")
    if coverage["cell_type"].duplicated().any():
        raise ValueError("population_coverage contains duplicate cell_type identifiers.")
    counts = _numeric(coverage["n_cells"], "population_coverage.n_cells")
    if (counts.dropna() % 1 != 0).any():
        raise ValueError("population_coverage.n_cells must contain integer counts.")
    coverage["n_cells"] = pd.array(counts, dtype="Int64")
    for row in coverage.itertuples(index=False):
        status, count = row.measurement_status, row.n_cells
        if status not in {"observed", "absent", "unmeasured"}:
            raise ValueError("measurement_status must be observed, absent, or unmeasured.")
        valid = ((status == "observed" and not pd.isna(count) and count > 0)
                 or (status == "absent" and not pd.isna(count) and count == 0)
                 or (status == "unmeasured" and pd.isna(count)))
        if not valid:
            raise ValueError("Coverage requires observed n_cells>0, absent n_cells=0, or unmeasured n_cells=NA.")
    return coverage, raw, receipt


def _orientation(row):
    direction = row.get("directionality", pd.NA)
    if not _is_missing(direction):
        if direction == "Ligand-Receptor":
            return "a_to_b", "cpdb_directionality"
        # Explicit non-directional or unfamiliar categories must not be
        # overwritten by a guess from receptor flags.
        return "unresolved", "unresolved"
    a, b = row.get("receptor_a", pd.NA), row.get("receptor_b", pd.NA)
    if not _is_missing(a) and not _is_missing(b) and a != b:
        return ("b_to_a" if a else "a_to_b"), "single_receptor_annotation"
    return "unresolved", "unresolved"


def cellphonedb_results(
    means, *, source_id, sample_id, condition, method, method_version,
    database_version, normalization, pvalues=None, significant_means=None,
    interaction_scores=None, population_coverage=None, separator="|",
    expression_threshold=None, provenance=None, interaction_catalog=None,
    components=None, expression=None, population_pairs=None, min_cells=1,
    donor_id=None, pool_id=None,
):
    """Import one externally generated CellPhoneDB run into an inspectable result.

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
    """
    if means is None:
        raise TypeError("means must be a pandas DataFrame or a local TSV/CSV path.")
    donor_id, pool_id, extra = _provenance_identities(provenance, donor_id, pool_id)
    for name, value in (("source_id", source_id), ("condition", condition),
                        ("method_version", method_version), ("database_version", database_version),
                        ("normalization", normalization)):
        _label(value, name)
    if sample_id is not None:
        _label(sample_id, "sample_id")
    _label(separator, "separator")
    method = "analysis" if method == "simple_analysis" else method
    if method not in {"analysis", "statistical_analysis", "degs_analysis"}:
        raise ValueError("method must be analysis, statistical_analysis, or degs_analysis.")
    if pvalues is not None and method != "statistical_analysis":
        raise ValueError("pvalues are cell-label-specificity results and require statistical_analysis.")
    if expression_threshold is not None:
        if isinstance(expression_threshold, (bool, np.bool_)):
            raise ValueError("expression_threshold must be a real fraction in [0, 1].")
        expression_threshold = float(expression_threshold)
        if not np.isfinite(expression_threshold) or not 0 <= expression_threshold <= 1:
            raise ValueError("expression_threshold must be a real fraction in [0, 1].")
    supplied = {"means": means, "pvalues": pvalues, "significant_means": significant_means,
                "interaction_scores": interaction_scores}
    raw_tables, receipts, tables = {}, {}, {}
    metadata = None
    for name, value in supplied.items():
        if value is None:
            continue
        raw_tables[name], receipts[name] = _read_table(value, name)
        empty_planned = (raw_tables[name].empty and interaction_catalog is not None
                         and population_pairs is not None)
        table, pair_columns, meta_columns = _prepare_table(
            raw_tables[name], name, separator, require_identity=("catalog" if interaction_catalog is not None else True) if name == "means" else False,
            require_pairs=not empty_planned)
        if name == "means":
            pairs, ids = pair_columns, table.index
            metadata = table[meta_columns].copy(deep=True)
        else:
            if set(table.index) != set(ids):
                raise ValueError(f"{name} interaction identifiers do not exactly match means.")
            if set(pair_columns) != set(pairs):
                raise ValueError(f"{name} cell-type pair columns do not exactly match means.")
            table = table.reindex(ids)
            for column in meta_columns:
                if column in metadata:
                    if not all(_same(a, b) for a, b in zip(metadata[column], table[column])):
                        raise ValueError(f"{name} has conflicting metadata in {column!r}.")
                else:
                    metadata[column] = table[column]
        tables[name] = table
    if "significant_means" in tables:
        # A selected value can be zero in older outputs; keep that convention.
        # Every nonzero selected mean must still refer to the same measurement.
        sig = tables["significant_means"][pairs].to_numpy()
        base = tables["means"][pairs].to_numpy()
        selected = np.isfinite(sig) & (sig != 0)
        if np.any(selected & (~np.isfinite(base) | ~np.isclose(sig, base, rtol=1e-7, atol=1e-12))):
            raise ValueError("significant_means contains nonzero values inconsistent with means.")
    coverage, coverage_raw, coverage_receipt = _coverage(population_coverage, source_id, sample_id, condition)
    if coverage_raw is not None:
        raw_tables["population_coverage"] = coverage_raw
        receipts["population_coverage"] = coverage_receipt
    # Validate every native reported value before selecting a smaller pair
    # roster. Selection must not hide contradictory upstream measurements.
    unavailable = set(coverage.loc[coverage.measurement_status.isin(
        ["absent", "unmeasured"]), "cell_type"])
    unavailable_pairs = [pair for pair in pairs if unavailable.intersection(pair.split(separator))]
    if unavailable_pairs and any(table[unavailable_pairs].notna().any().any() for table in tables.values()):
        raise ValueError("Finite native interaction estimates conflict with declared absent or unmeasured populations.")
    from ._cellphonedb_coverage import complete_catalog, component_coverage, normalize_roles
    for identity, value in (("donor_id", donor_id), ("pool_id", pool_id)):
        if value is not None:
            _label(value, identity)
        if identity in coverage and not all(_same(x, value) for x in coverage[identity]):
            raise ValueError(f"population_coverage contains conflicting {identity} values.")
    metadata, pairs, tables = complete_catalog(
        metadata, pairs, tables, interaction_catalog, population_pairs, coverage,
        separator, raw_tables, receipts)
    if not any(separator in column for column in raw_tables["means"]) and metadata.empty:
        raise ValueError("Empty native results without pair columns require a nonempty planned interaction catalog.")
    ids = metadata.index
    n_rows = len(ids)
    # Row-major order follows the original means table and its pair columns.
    long = metadata.loc[metadata.index.repeat(len(pairs))].reset_index(drop=True)
    long["source_id"], long["sample_id"], long["condition"] = source_id, sample_id, condition
    long["donor_id"], long["pool_id"] = donor_id, pool_id
    long["method"], long["method_version"] = method, method_version
    long["database_version"], long["normalization"] = database_version, normalization
    long["cell_type_pair"] = np.tile(pairs, n_rows)
    pair_labels = [pair.split(separator) for pair in pairs]
    long["cell_type_a"] = np.tile([x[0] for x in pair_labels], n_rows)
    long["cell_type_b"] = np.tile([x[1] for x in pair_labels], n_rows)
    for name, output in _SCORES.items():
        long[output] = tables[name][pairs].to_numpy().reshape(-1) if name in tables else np.nan
    orientations = [_orientation(row) for _, row in metadata.iterrows()]
    long["direction_status"] = np.repeat([x[0] for x in orientations], len(pairs))
    long["direction_basis"] = np.repeat([x[1] for x in orientations], len(pairs))
    for column in ("sender", "receiver", "sender_partner", "receiver_partner"):
        long[column] = pd.Series(pd.NA, index=long.index, dtype=object)
    for direction, first, second in (("a_to_b", "a", "b"), ("b_to_a", "b", "a")):
        selected = long["direction_status"] == direction
        for output, side in (("sender", first), ("receiver", second)):
            long.loc[selected, output] = long.loc[selected, f"cell_type_{side}"]
            long.loc[selected, f"{output}_partner"] = long.loc[selected, f"partner_{side}"]
    lookup = coverage.set_index("cell_type")
    for side in ("a", "b"):
        long[f"n_cells_{side}"] = pd.array(long[f"cell_type_{side}"].map(lookup["n_cells"]), dtype="Int64")
        status = long[f"cell_type_{side}"].map(lookup["measurement_status"]).astype(object)
        long[f"population_status_{side}"] = status.where(status.notna(), "unknown")
    absent = (long[["population_status_a", "population_status_b"]] == "absent").any(axis=1)
    unmeasured = (long[["population_status_a", "population_status_b"]] == "unmeasured").any(axis=1)
    unknown = (long[["population_status_a", "population_status_b"]] == "unknown").any(axis=1)
    reported = long[list(_SCORES.values())].notna().any(axis=1)
    if ((absent | unmeasured) & reported).any():
        raise ValueError("Finite interaction estimates conflict with declared absent or unmeasured populations.")
    long["coverage_status"] = np.select([absent, unmeasured, unknown],
                                          ["population_absent", "population_unmeasured", "coverage_unknown"],
                                          default="observed")
    long["molecular_coverage_status"] = "not_assessed"
    long["mean_status"] = np.where(long["mean"].isna(), "unavailable", "reported")
    component_table = component_coverage(long, coverage, components, expression,
        source_id, sample_id, condition, donor_id, pool_id, min_cells,
        expression_threshold, raw_tables, receipts)
    normalize_roles(long)
    report = {
        "source_id": source_id, "sample_id": sample_id, "condition": condition,
        "method": method, "method_version": method_version, "database_version": database_version,
        "normalization": normalization, "separator": separator, "donor_id": donor_id, "pool_id": pool_id,
        "expression_threshold": expression_threshold, "input_files": receipts,
        "biological_sample_resolved": sample_id is not None,
        "condition_test_performed": False,
        "pvalue_semantics": "cell_label_permutation_specificity; p=1 may also indicate threshold failure",
        "mean_semantics": "upstream partner-expression mean; not an interaction probability",
        "score_semantics": "upstream within-run scaled expression product; not calibrated between runs",
        "subunit_coverage": "not_assessed; requires explicit component identities and measured expression",
    }
    report["direction_policy"] = "Explicit Ligand-Receptor: A ligand/sender, B receptor/receiver. Unequal receptor flags only when directionality is absent; other categories unresolved. Database annotations are not measured signaling."
    if components is not None:
        report["subunit_coverage"] = "explicit complete membership and per-population expression; all required subunits fraction > threshold"
        report["min_cells"] = int(min_cells)
    if set(extra) & set(report):
        raise ValueError("provenance cannot override explicit import context or interpretation fields.")
    report.update(extra)
    long.attrs["provenance"] = deepcopy(report)
    long.attrs["cellphonedb_schema_version"] = 1
    return {"schema_version": 1, "interactions": long, "population_coverage": coverage,
            "provenance": report, "input_tables": raw_tables, "components": component_table}

"""Compatibility adapter for the earlier explicit-coverage CellPhoneDB API."""
from __future__ import annotations

from copy import deepcopy

import pandas as pd

from ._cellphonedb import _label, _read_table, cellphonedb_results


def cellphonedb(means, *, catalog, components, populations, expression, context,
               provenance, pvalues=None, pairs=None, min_cells=20,
               expression_threshold=0.1, separator="|"):
    """Adapt the original coverage API to :func:`cellphonedb_results`.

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
    """
    context, provenance = deepcopy(dict(context)), deepcopy(dict(provenance))
    required = {"dataset_id", "sample_id", "condition", "biological_unit", "pool_id"}
    if not required <= set(context) or set(context) - required - {"donor_id"}:
        raise ValueError("context must contain exactly dataset_id, sample_id, condition, biological_unit, pool_id (optional donor_id).")
    for key, value in context.items():
        _label(value, key)
    for key in ("method", "method_version", "database_version", "normalization", "score_definition", "measurement_type"):
        _label(provenance.get(key), key)
    methods = {"method1": "analysis", "method2": "statistical_analysis", "method3": "degs_analysis"}
    if provenance["method"] not in methods:
        raise ValueError("method must be method1, method2 or method3.")
    if pvalues is not None and provenance["method"] != "method2":
        raise ValueError("Permutation pvalues require method2 provenance.")
    if provenance["measurement_type"] not in {"measured_rna", "transferred_expression", "gene_activity"}:
        raise ValueError("Unknown measurement_type.")
    prefix = context["dataset_id"] + "::"
    if not context["sample_id"].startswith(prefix):
        raise ValueError("sample_id must be source-qualified by dataset_id.")
    pop, pop_receipt = _read_table(populations, "populations")
    measured, expression_receipt = _read_table(expression, "expression")
    required_pop = {"cell_type", "state_id", "sample_id", "n_cells"}
    if not required_pop <= set(pop) or pop.empty:
        raise ValueError("populations requires cell_type, state_id, sample_id and n_cells.")
    if pop.state_id.isna().any() or pop.state_id.duplicated().any() or not all(
            isinstance(v, str) and v.startswith(prefix) for v in pop.state_id):
        raise ValueError("populations must have unique source-qualified state_id values.")
    for frame, name in ((pop, "populations"), (measured, "expression")):
        if "sample_id" not in frame:
            raise ValueError(f"{name} requires sample_id.")
        for key in set(frame) & set(context):
            if not frame[key].eq(context[key]).all():
                raise ValueError(f"{name}: conflicting {key}.")
    counts = pd.to_numeric(pop.n_cells, errors="raise")
    pop["measurement_status"] = "observed"
    pop.loc[counts.eq(0), "measurement_status"] = "absent"
    pop.loc[counts.isna(), "measurement_status"] = "unmeasured"
    if pairs is None:
        labels = pop[["cell_type"]].astype(object)
        pairs = labels.rename(columns={"cell_type": "cell_type_a"}).merge(
            labels.rename(columns={"cell_type": "cell_type_b"}), how="cross")
    extra = {k: v for k, v in provenance.items() if k not in {
        "method", "method_version", "database_version", "normalization"}}
    result = cellphonedb_results(means, source_id=context["dataset_id"], sample_id=context["sample_id"],
        condition=context["condition"], method=methods[provenance["method"]],
        method_version=provenance["method_version"], database_version=provenance["database_version"],
        normalization=provenance["normalization"], pvalues=pvalues, interaction_catalog=catalog,
        components=components, expression=measured, population_coverage=pop, population_pairs=pairs,
        min_cells=min_cells, expression_threshold=expression_threshold, separator=separator,
        donor_id=context.get("donor_id"), pool_id=context["pool_id"], provenance=extra)
    frame = result["interactions"]
    for old, new in {"dataset_id": "source_id", "pair": "cell_type_pair", "cpdb_mean": "mean",
                     "specificity_pvalue": "pvalue", "direction": "direction_status"}.items():
        frame[old] = frame[new]
    for key in ("biological_unit",):
        frame[key] = context[key]
    for table in (result["components"], result["population_coverage"]):
        for key, value in context.items():
            table[key] = value
    result["input_tables"]["populations"] = _read_table(populations, "populations")[0]
    result["input_tables"]["expression"] = measured.copy(deep=True)
    result["provenance"]["input_files"].update(populations=pop_receipt, expression=expression_receipt)
    result["populations"] = result["population_coverage"]
    result["metadata"] = {"schema_version": 1, "context": context, "provenance": provenance,
        "source_sha256": {k: v["sha256"] for k, v in result["provenance"]["input_files"].items()},
        "min_cells": min_cells, "expression_threshold": expression_threshold, "separator": separator,
        "pvalue_meaning": "cell_label_permutation_specificity" if pvalues is not None else "not_supplied",
        "estimate_meaning": "upstream_mean_when_all_explicit_coverage_requirements_pass",
        "limitations": ["No biological-sample condition inference is performed.",
                        "Complete required component membership must be supplied by the caller.",
                        "Expression compatibility does not establish signaling or causality."],
        "canonical_provenance": result["provenance"]}
    # Preserve original receipt names alongside canonical names.
    for old, new in (("catalog", "interaction_catalog"), ("pairs", "population_pairs")):
        if new in result["metadata"]["source_sha256"]:
            result["metadata"]["source_sha256"][old] = result["metadata"]["source_sha256"][new]
    # The adapter adds original file receipts after canonical normalization.
    # Keep table-level provenance identical to the returned canonical report.
    frame.attrs["provenance"] = deepcopy(result["provenance"])
    return result

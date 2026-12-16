"""Coverage and role normalization for the single CellPhoneDB table parser."""
from __future__ import annotations

import numpy as np
import pandas as pd


def complete_catalog(metadata, pairs, tables, catalog, requested, coverage,
                     separator, raw, receipts):
    from ._cellphonedb import _prepare_table, _read_table, _same, _label

    native_direction = metadata.get("directionality", pd.Series(index=metadata.index, dtype=object)).notna()
    if catalog is not None:
        raw["interaction_catalog"], receipts["interaction_catalog"] = _read_table(catalog, "interaction_catalog")
        cat, cat_pairs, _ = _prepare_table(raw["interaction_catalog"], "interaction_catalog",
            separator, require_identity="catalog", require_pairs=False)
        if cat_pairs:
            raise ValueError("interaction_catalog must contain metadata, not population pair scores.")
        if not set(metadata.index) <= set(cat.index):
            raise ValueError("means includes interaction IDs outside catalog.")
        expanded = metadata.reindex(cat.index).copy()
        for column in cat:
            if column in expanded:
                both = expanded[column].notna() & cat[column].notna()
                if not all(_same(a, b) for a, b in zip(expanded.loc[both, column], cat.loc[both, column])):
                    raise ValueError(f"means/catalog disagree on {column}.")
                expanded[column] = expanded[column].where(expanded[column].notna(), cat[column])
            else:
                expanded[column] = cat[column]
        metadata = expanded
    metadata["directionality_source"] = np.where(
        native_direction.reindex(metadata.index, fill_value=False), "native_table",
        np.where(metadata.get("directionality", pd.Series(index=metadata.index, dtype=object)).notna(),
                 "interaction_catalog", "absent"))
    if requested is not None:
        raw["population_pairs"], receipts["population_pairs"] = _read_table(requested, "population_pairs")
        selected = raw["population_pairs"]
        keys = ["cell_type_a", "cell_type_b"]
        if not set(keys) <= set(selected) or selected.empty:
            raise ValueError("population_pairs requires nonempty cell_type_a/cell_type_b rows.")
        if selected.duplicated(keys).any():
            raise ValueError("population_pairs contains duplicate ordered pairs.")
        for col in keys:
            for value in selected[col]:
                _label(value, col)
                if separator in value:
                    raise ValueError("population pair label contains separator.")
        labels = set(coverage.cell_type)
        if not {label for pair in pairs for label in pair.split(separator)} <= labels:
            raise ValueError("Native population pair contains a cell type outside the population roster.")
        if not (set(selected.cell_type_a) | set(selected.cell_type_b)) <= labels:
            raise ValueError("Requested population pairs must belong to the population roster.")
        pairs = (selected.cell_type_a.astype(object) + separator + selected.cell_type_b.astype(object)).tolist()
    tables = {name: table.reindex(index=metadata.index, columns=pairs) for name, table in tables.items()}
    return metadata, pairs, tables


def component_coverage(long, populations, components, expression, source_id, sample_id,
                       condition, donor_id, pool_id, min_cells, threshold, raw, receipts):
    from ._cellphonedb import _label, _numeric, _read_table, _same

    if components is None and expression is None:
        return pd.DataFrame()
    if components is None or expression is None or populations.empty or threshold is None:
        raise ValueError("Component screening requires components, expression, population_coverage and expression_threshold.")
    if isinstance(min_cells, (bool, np.bool_)) or not np.isfinite(min_cells) or min_cells < 1 or int(min_cells) != min_cells:
        raise ValueError("min_cells must be a positive integer.")
    spec = {"components": (components, ["partner", "gene"]),
            "expression": (expression, ["cell_type", "gene", "mean_expression", "fraction_expressing"])}
    checked = {}
    for name, (value, required) in spec.items():
        raw[name], receipts[name] = _read_table(value, name)
        frame = raw[name].copy(deep=True)
        if not set(required) <= set(frame):
            raise ValueError(f"{name} requires columns {required}.")
        keys = ["partner", "gene"] if name == "components" else ["cell_type", "gene"]
        if frame.duplicated(keys).any():
            raise ValueError(f"{name} contains duplicate keys {keys}.")
        for key in keys:
            for value in frame[key]:
                _label(value, f"{name}.{key}")
            frame[key] = frame[key].astype(object)
        for key, expected in (("source_id", source_id), ("sample_id", sample_id),
                              ("condition", condition), ("donor_id", donor_id), ("pool_id", pool_id)):
            if key in frame and not all(_same(v, expected) for v in frame[key]):
                raise ValueError(f"{name} contains conflicting {key} values.")
        checked[name] = frame
    members, measured = checked["components"], checked["expression"]
    partners = set(long.partner_a) | set(long.partner_b)
    if not partners <= set(members.partner):
        raise ValueError("Required component membership is missing for a catalog partner.")
    if not set(measured.cell_type) <= set(populations.cell_type):
        raise ValueError("expression includes cell types outside the population roster.")
    for column, upper in (("mean_expression", None), ("fraction_expressing", 1)):
        measured[column] = _numeric(measured[column], f"expression {column} out of bounds", upper=upper)
    unavailable = populations.loc[populations.measurement_status.isin(["absent", "unmeasured"]), "cell_type"]
    if measured.loc[measured.cell_type.isin(unavailable), ["mean_expression", "fraction_expressing"]].notna().any().any():
        raise ValueError("An absent/unmeasured population cannot have expression measurements.")
    coverage = members[members.partner.isin(partners)].merge(populations, how="cross").merge(
        measured[["cell_type", "gene", "mean_expression", "fraction_expressing"]],
        on=["cell_type", "gene"], how="left", validate="many_to_one")
    coverage["measurement_available"] = coverage[["mean_expression", "fraction_expressing"]].notna().all(axis=1)
    coverage["component_supported"] = coverage.measurement_available & coverage.fraction_expressing.gt(threshold)
    support = coverage.groupby(["partner", "cell_type"], sort=False, observed=True).agg(
        required_subunits=("gene", "size"), measured_subunits=("measurement_available", "sum"),
        supported_subunits=("component_supported", "sum"), min_fraction=("fraction_expressing", "min"))
    for side in ("a", "b"):
        index = pd.MultiIndex.from_arrays([long[f"partner_{side}"], long[f"cell_type_{side}"]])
        for column in support:
            long[f"{column}_{side}"] = support[column].reindex(index).to_numpy()
        if "state_id" in populations:
            long[f"state_id_{side}"] = long[f"cell_type_{side}"].map(populations.set_index("cell_type").state_id)
        reasons = [
            ("population_absent", long[f"population_status_{side}"].eq("absent")),
            ("population_unmeasured", long[f"population_status_{side}"].eq("unmeasured")),
            ("coverage_unknown", long[f"population_status_{side}"].eq("unknown")),
            ("insufficient_cells", long[f"n_cells_{side}"].lt(min_cells).fillna(False)),
            ("component_unmeasured", long[f"measured_subunits_{side}"].lt(long[f"required_subunits_{side}"])),
            ("below_expression_threshold", long[f"supported_subunits_{side}"].lt(long[f"measured_subunits_{side}"])),
        ]
        status = pd.Series("", index=long.index, dtype=object)
        for reason, mask in reasons:
            status.loc[mask] += reason + ";"
        long[f"support_status_{side}"] = status.str.rstrip(";").replace("", "supported")
    # Keep native scores unchanged, including reported zeros. Eligibility is a
    # separate quantity; unresolved molecular direction cannot pass this screen.
    long["status"] = ""
    for side in ("a", "b"):
        for reason in ("population_absent", "population_unmeasured", "coverage_unknown", "insufficient_cells",
                       "component_unmeasured", "below_expression_threshold"):
            mask = long[f"support_status_{side}"].str.contains(reason) & ~long.status.str.contains(reason)
            long.loc[mask, "status"] += reason + ";"
    long.loc[long["mean"].isna(), "status"] += "upstream_unavailable;"
    long.loc[long.direction_status.eq("unresolved"), "status"] += "direction_unresolved;"
    long["status"] = long.status.str.rstrip(";").replace("", "available")
    long["estimate"] = long["mean"].where(long.status.eq("available"))
    long["interaction_eligible"] = long.status.eq("available")
    supported = long.support_status_a.eq("supported") & long.support_status_b.eq("supported")
    long["molecular_coverage_status"] = np.where(supported, "supported", "unsupported")
    for key, value in (("source_id", source_id), ("sample_id", sample_id), ("condition", condition),
                       ("donor_id", donor_id), ("pool_id", pool_id)):
        coverage[key] = value
    return coverage


def normalize_roles(long):
    """Map both molecular and population roles with the same direction decision."""
    long["ligand_partner"], long["receptor_partner"] = long.sender_partner, long.receiver_partner
    long["population_pair_type"] = np.where(long.sender.isna(), "unresolved",
        np.where(long.sender.fillna("").eq(long.receiver.fillna("")), "same-population", "between-populations"))
    mapping = {"n_cells": "n_cells", "population_status": "population_status", "state_id": "state_id",
               "required_subunits": "n_required_subunits", "measured_subunits": "n_measured_subunits",
               "supported_subunits": "n_supported_subunits", "min_fraction": "min_expression_fraction",
               "support_status": "subunit_status", "secreted": "secreted", "transmembrane": "transmembrane"}
    for original, suffix in mapping.items():
        if not all(f"{original}_{side}" in long for side in ("a", "b")):
            continue
        population = original in {"n_cells", "population_status", "state_id"}
        for role, mol, forward, reverse in (("sender", "ligand", "a", "b"), ("receiver", "receptor", "b", "a")):
            column = f"{role if population else mol}_{suffix}"
            long[column] = long[f"{original}_{forward}"].astype(object).where(
                long.direction_status.eq("a_to_b"), long[f"{original}_{reverse}"].astype(object))
            long.loc[long.direction_status.eq("unresolved"), column] = pd.NA

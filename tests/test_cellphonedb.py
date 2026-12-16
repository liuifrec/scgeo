"""Synthetic contract tests; these fixtures are not biological CPDB results."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from scgeo.get._cellphonedb import cellphonedb_results


@pytest.fixture
def means():
    return pd.DataFrame({
        "id_cp_interaction": ["CPI-directed", "CPI-legacy", "CPI-ambiguous"],
        "interacting_pair": ["L_R_complex", "OLD_R_OLD_L", "R1_R2"],
        "partner_a": ["simple:PL", "simple:PR", "simple:P1"],
        "partner_b": ["complex:R_complex", "simple:PL2", "simple:P2"],
        "gene_a": ["L", "OLD_R", "R1"],
        "gene_b": [np.nan, "OLD_L", "R2"],
        "secreted": [True, True, False],
        "receptor_a": [False, True, True],
        "receptor_b": [True, False, True],
        "directionality": ["Ligand-Receptor", None, "Receptor-Receptor"],
        "annotation_strategy": ["curated"] * 3,
        "Sender|Receiver": [1.5, 0.0, np.nan],
        "Receiver|Sender": [2.0, 3.0, 4.0],
    })


@pytest.fixture
def context():
    return dict(source_id="study_A", sample_id="donor01_control", condition="control",
                method="analysis", method_version="5.0.1", database_version="5.0.0",
                normalization="library-size normalized, log1p")


def test_direction_preserves_partner_assignment_and_ambiguity(means, context):
    before = means.copy(deep=True)
    result = cellphonedb_results(means, **context)
    out = result["interactions"].set_index(["id_cp_interaction", "cell_type_pair"])
    directed = out.loc[("CPI-directed", "Sender|Receiver")]
    assert directed["sender"] == "Sender"
    assert directed["receiver"] == "Receiver"
    assert directed["receiver_partner"] == "complex:R_complex"
    assert pd.isna(directed["gene_b"])
    assert directed["direction_basis"] == "cpdb_directionality"
    reverse = out.loc[("CPI-legacy", "Sender|Receiver")]
    assert reverse["sender"] == "Receiver"
    assert reverse["receiver"] == "Sender"
    assert reverse["receiver_partner"] == "simple:PR"
    assert reverse["direction_basis"] == "single_receptor_annotation"
    ambiguous = out.loc[("CPI-ambiguous", "Sender|Receiver")]
    assert ambiguous["direction_status"] == "unresolved"
    assert pd.isna(ambiguous["sender"]) and pd.isna(ambiguous["receiver"])
    assert len(out) == 6  # Ambiguous directions and missing scores are retained.
    pd.testing.assert_frame_equal(means, before)
    pd.testing.assert_frame_equal(result["input_tables"]["means"], before)
    assert result["provenance"]["condition_test_performed"] is False
    assert set(result["interactions"]["database_version"]) == {"5.0.0"}
    assert set(result["interactions"]["normalization"]) == {context["normalization"]}


def test_categorical_input_metadata_preserves_identity_direction_and_missingness(means, context):
    expected = cellphonedb_results(means, **context)["interactions"]
    categorical = means.copy()
    for column in ("id_cp_interaction", "interacting_pair", "partner_a", "partner_b",
                   "gene_a", "gene_b", "directionality", "annotation_strategy"):
        categorical[column] = pd.Categorical(categorical[column]).add_categories(["unused_category"])
    actual = cellphonedb_results(categorical, **context)["interactions"]
    assert len(actual) == len(expected)
    columns = ["id_cp_interaction", "cell_type_a", "cell_type_b", "sender", "receiver",
               "direction_status", "direction_basis"]
    pd.testing.assert_frame_equal(actual[columns].astype(object), expected[columns].astype(object))
    pd.testing.assert_series_equal(actual["mean"], expected["mean"])


def test_id_and_pair_alignment_do_not_depend_on_order(means, context):
    pvalues = means.copy(deep=True)
    pvalues["Sender|Receiver"] = [0.01, 1.0, np.nan]
    pvalues["Receiver|Sender"] = [0.1, 0.0, 0.3]
    pvalues = pvalues.iloc[::-1, ::-1]
    context["method"] = "statistical_analysis"
    result = cellphonedb_results(means, pvalues=pvalues, **context)
    out = result["interactions"].set_index(["id_cp_interaction", "cell_type_pair"])
    assert out.loc[("CPI-directed", "Sender|Receiver"), "pvalue"] == 0.01
    assert out.loc[("CPI-legacy", "Receiver|Sender"), "pvalue"] == 0.0
    assert out.loc[("CPI-legacy", "Sender|Receiver"), "pvalue"] == 1.0
    assert "threshold failure" in result["provenance"]["pvalue_semantics"]
    assert "tested" not in out.columns  # p=1 does not establish test eligibility.


def test_unselected_values_are_not_zero_filled_or_used_as_strength(means, context):
    sig = means.copy(deep=True)
    sig["Sender|Receiver"] = [np.nan, 0.0, np.nan]
    sig["Receiver|Sender"] = [2.0, 0.0, np.nan]
    scores = means.copy(deep=True)
    scores["Sender|Receiver"] = [0.0, 24.0, np.nan]
    scores["Receiver|Sender"] = [45.0, 0.0, 1.0]
    result = cellphonedb_results(means, significant_means=sig, interaction_scores=scores, **context)
    out = result["interactions"].set_index(["id_cp_interaction", "cell_type_pair"])
    row = out.loc[("CPI-directed", "Sender|Receiver")]
    assert row["mean"] == 1.5 and row["interaction_score"] == 0.0
    assert pd.isna(row["significant_mean"])
    legacy_zero = out.loc[("CPI-legacy", "Receiver|Sender")]
    assert legacy_zero["mean"] == 3.0 and legacy_zero["significant_mean"] == 0.0
    assert pd.isna(out.loc[("CPI-ambiguous", "Sender|Receiver"), "mean"])
    assert result["interactions"]["pvalue"].isna().all()


def test_absent_population_count_stays_distinct_from_missing_estimate(means, context):
    missing = means.copy(deep=True)
    missing[["Sender|Receiver", "Receiver|Sender"]] = np.nan
    coverage = pd.DataFrame({"cell_type": ["Sender", "Receiver", "Unmeasured"],
                             "n_cells": [20, 0, np.nan],
                             "measurement_status": ["observed", "absent", "unmeasured"]})
    result = cellphonedb_results(missing, population_coverage=coverage, **context)
    out = result["interactions"]
    assert set(out["coverage_status"]) == {"population_absent"}
    assert out["mean"].isna().all()
    assert out.iloc[0]["n_cells_b"] == 0
    assert out["molecular_coverage_status"].eq("not_assessed").all()
    assert len(out) == 6  # No synthetic interactions with Unmeasured are created.
    assert pd.isna(result["population_coverage"].set_index("cell_type").loc["Unmeasured", "n_cells"])
    missing.loc[0, "Sender|Receiver"] = 0.0
    with pytest.raises(ValueError, match="conflict with declared absent"):
        cellphonedb_results(missing, population_coverage=coverage, **context)


def test_partial_coverage_and_observed_zero_are_preserved(means, context):
    coverage = pd.DataFrame({"cell_type": ["Sender", "AbsentExtra"], "n_cells": [2, 0],
                             "measurement_status": ["observed", "absent"]})
    result = cellphonedb_results(means, population_coverage=coverage, **context)
    out = result["interactions"]
    assert out["coverage_status"].eq("coverage_unknown").all()
    assert pd.isna(out.iloc[0]["n_cells_b"])
    assert out.iloc[2]["mean"] == 0.0
    assert out.iloc[2]["mean_status"] == "reported"
    assert len(result["population_coverage"]) == 2


def test_unmeasured_population_with_na_is_retained(means, context):
    means[["Sender|Receiver", "Receiver|Sender"]] = np.nan
    coverage = pd.DataFrame({"cell_type": ["Sender", "Receiver"], "n_cells": [15, np.nan],
                             "measurement_status": ["observed", "unmeasured"]})
    result = cellphonedb_results(means, population_coverage=coverage, **context)
    assert result["interactions"]["coverage_status"].eq("population_unmeasured").all()


@pytest.mark.parametrize("corruption", ["duplicate_id", "missing_id", "extra_id", "missing_pair", "partner_conflict"])
def test_mismatched_identity_or_pairs_fail_closed(means, context, corruption):
    pvalues = means.copy(deep=True)
    pvalues[["Sender|Receiver", "Receiver|Sender"]] = 0.1
    if corruption == "duplicate_id":
        pvalues.loc[1, "id_cp_interaction"] = pvalues.loc[0, "id_cp_interaction"]
    elif corruption == "missing_id":
        pvalues = pvalues.iloc[:-1]
    elif corruption == "extra_id":
        pvalues.loc[2, "id_cp_interaction"] = "CPI-foreign"
    elif corruption == "missing_pair":
        pvalues = pvalues.drop(columns="Receiver|Sender")
    else:
        pvalues.loc[0, "partner_a"] = "simple:DIFFERENT"
    context["method"] = "statistical_analysis"
    with pytest.raises(ValueError, match="duplicate|match|conflicting"):
        cellphonedb_results(means, pvalues=pvalues, **context)


@pytest.mark.parametrize("bad", ["False-ish", "0", 0, 1, np.inf])
def test_boolean_coercion_cannot_turn_invalid_data_into_receptors(means, context, bad):
    means["receptor_a"] = means["receptor_a"].astype(object)
    means.loc[0, "receptor_a"] = bad
    with pytest.raises(ValueError, match="true/false"):
        cellphonedb_results(means, **context)


@pytest.mark.parametrize("bad", [np.inf, -np.inf, -1.0, "not-a-number", True, 1 + 2j])
def test_invalid_numeric_measurements_are_not_coerced(means, context, bad):
    means["Sender|Receiver"] = means["Sender|Receiver"].astype(object)
    means.loc[0, "Sender|Receiver"] = bad
    with pytest.raises(ValueError, match="numeric|finite"):
        cellphonedb_results(means, **context)


def test_invalid_pvalues_and_wrong_statistical_method_are_rejected(means, context):
    pvalues = means.copy(deep=True)
    with pytest.raises(ValueError, match="require statistical_analysis"):
        cellphonedb_results(means, pvalues=pvalues, **context)
    context["method"] = "statistical_analysis"
    with pytest.raises(ValueError, match="between 0 and 1"):
        cellphonedb_results(means, pvalues=pvalues, **context)


def test_ambiguous_delimiters_duplicates_and_reserved_columns_fail(means, context):
    for table, error in [
        (means.rename(columns={"Sender|Receiver": "Sender|inside|Receiver"}), "Ambiguous"),
        (means.rename(columns={"Receiver|Sender": "Sender|Receiver"}), "duplicate column"),
        (means.assign(receiver="a misleading prior assignment"), "reserved output"),
    ]:
        with pytest.raises(ValueError, match=error):
            cellphonedb_results(table, **context)


def test_population_coverage_identity_and_count_conflicts_fail(means, context):
    coverage = pd.DataFrame({"cell_type": ["Sender", "Receiver"], "n_cells": [10, 20],
                             "measurement_status": ["observed", "observed"]})
    for column, values, error in [
        ("sample_id", ["another_sample"] * 2, "conflicting sample_id"),
        ("cell_type", ["Sender"] * 2, "duplicate cell_type"),
        ("n_cells", [1.5, 20], "integer counts"),
        ("n_cells", [0, 20], "observed n_cells"),
        ("measurement_status", ["unmeasured", "observed"], "unmeasured n_cells"),
    ]:
        invalid = coverage.assign(**{column: values})
        with pytest.raises(ValueError, match=error):
            cellphonedb_results(means, population_coverage=invalid, **context)


def test_tsv_roundtrip_preserves_na_identifier_and_file_provenance(means, context, tmp_path):
    means.loc[0, "gene_a"] = "NA"
    path = tmp_path / "means.tsv"
    means.to_csv(path, sep="\t", index=False)
    result = cellphonedb_results(path, **context)
    assert result["interactions"].iloc[0]["gene_a"] == "NA"
    assert pd.isna(result["interactions"].iloc[0]["gene_b"])
    assert result["interactions"].iloc[0]["receiver"] == "Receiver"
    receipt = result["provenance"]["input_files"]["means"]
    assert receipt["path"] == str(path) and len(receipt["sha256"]) == 64


def test_duplicate_file_headers_are_detected_before_pandas_mangling(means, context, tmp_path):
    path = tmp_path / "means.tsv"
    means.rename(columns={"Receiver|Sender": "Sender|Receiver"}).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="duplicate column"):
        cellphonedb_results(path, **context)


def test_no_sample_replication_or_provenance_override_is_invented(means, context):
    context["sample_id"] = None
    extra = {"input_layer": "log1p", "database_sha256": "fixture", "parameters": {"seed": 4}}
    before = deepcopy(extra)
    result = cellphonedb_results(means, provenance=extra, **context)
    assert result["interactions"]["sample_id"].isna().all()
    assert result["provenance"]["biological_sample_resolved"] is False
    assert result["provenance"]["condition_test_performed"] is False
    result["provenance"]["parameters"]["seed"] = 99
    assert extra == before
    for invalid in ({"sample_id": "invented"}, {"value": np.inf}):
        with pytest.raises(ValueError, match="override|finite"):
            cellphonedb_results(means, provenance=invalid, **context)


def test_significant_means_cannot_refer_to_a_different_measurement(means, context):
    sig = means.copy(deep=True)
    sig.loc[0, "Sender|Receiver"] = 900.0
    with pytest.raises(ValueError, match="inconsistent with means"):
        cellphonedb_results(means, significant_means=sig, **context)


def test_empty_tables_are_explicit_empty_results(means, context):
    result = cellphonedb_results(means.iloc[:0], **context)
    assert result["interactions"].empty
    assert {"id_cp_interaction", "receiver", "mean", "coverage_status"} <= set(result["interactions"].columns)

"""External communication evidence: exact joins, missingness, and semantics."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

import scgeo as sg


@pytest.fixture
def inputs():
    return {
        "means": pd.DataFrame({"id_cp_interaction": ["I1", "I2"],
            "partner_a": ["simple:L", "complex:R"], "partner_b": ["complex:R", "simple:L"],
            "S|R": [2., 0.], "R|S": [0., 3.]}),
        "catalog": pd.DataFrame({"id_cp_interaction": ["I1", "I2", "I3"],
            "partner_a": ["simple:L", "complex:R", "simple:L"],
            "partner_b": ["complex:R", "simple:L", "complex:R"],
            "receptor_a": [False, True, True], "receptor_b": [True, False, True],
            "directionality": ["Ligand-Receptor"] * 3}),
        "components": pd.DataFrame({"partner": ["simple:L", "complex:R", "complex:R"],
                                 "gene": ["L", "R1", "R2"]}),
        "populations": pd.DataFrame({"sample_id": ["D::s1"] * 3, "cell_type": ["S", "R", "Absent"],
                                  "state_id": ["D::S", "D::R", "D::Absent"], "n_cells": [25, 40, 0]}),
        "expression": pd.DataFrame({"sample_id": ["D::s1"] * 6, "cell_type": ["S"] * 3 + ["R"] * 3,
            "gene": ["L", "R1", "R2"] * 2, "mean_expression": [3., 0., 0., 0., 2., 2.],
            "fraction_expressing": [.6, 0., 0., 0., .4, .2]}),
        "context": {"dataset_id": "D", "sample_id": "D::s1", "condition": "stim",
                     "biological_unit": "D::donor1", "pool_id": "D::pool_stim"},
        "provenance": {"method": "method1", "method_version": "5.0.1", "database_version": "5.0.0",
                        "normalization": "log1p(CP10k)", "score_definition": "CPDB partner mean",
                        "measurement_type": "measured_rna"},
    }


def row(result, interaction="I1", pair="S|R"):
    return result["interactions"].set_index(["id_cp_interaction", "pair"]).loc[(interaction, pair)]


def test_orientation_subunits_and_read_only(inputs):
    inputs["means"]["interacting_pair"] = ["L_R", "R_L"]
    original = deepcopy(inputs)
    result = sg.get.cellphonedb(**inputs)
    metadata = result["metadata"]
    assert metadata["source_sha256"]["catalog"] == metadata["source_sha256"]["interaction_catalog"]
    assert metadata["source_sha256"]["pairs"] == metadata["source_sha256"]["population_pairs"]
    assert metadata["estimate_meaning"] == "upstream_mean_when_all_explicit_coverage_requirements_pass"
    assert len(metadata["limitations"]) == 3
    r = row(result)
    assert r.estimate == 2 and r.required_subunits_b == 2 and r.status == "available"
    assert r.interacting_pair == "L_R"
    assert r.sender_state_id == "D::S" and r.receiver_state_id == "D::R"
    reverse = row(result, "I2", "R|S")
    assert reverse.estimate == 3 and reverse.direction == "a_to_b"
    assert reverse.sender_state_id == "D::R" and reverse.receiver_state_id == "D::S"
    assert row(result, "I3").direction == "a_to_b"
    assert row(result, "I3").sender_state_id == "D::S"
    assert len(result["interactions"]) == 27
    for name, value in original.items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(inputs[name], value)
        else:
            assert inputs[name] == value


def test_missing_population_and_upstream_are_not_zero(inputs):
    result = sg.get.cellphonedb(**inputs)
    assert "population_absent" in row(result, pair="Absent|R").status
    assert pd.isna(row(result, pair="Absent|R").estimate)
    assert row(result, pair="Absent|R").n_cells_a == 0
    assert "upstream_unavailable" in row(result, "I3").status
    assert pd.isna(row(result, "I3").cpdb_mean)


@pytest.mark.parametrize("mode", ["missing", "undetected", "few_cells"])
def test_unmeasured_subunit_differs_from_zero_and_counts(inputs, mode):
    if mode == "missing":
        inputs["expression"] = inputs["expression"].iloc[:-1]
        expected = "component_unmeasured"
    elif mode == "undetected":
        inputs["expression"].loc[5, ["mean_expression", "fraction_expressing"]] = 0
        expected = "below_expression_threshold"
    else:
        inputs["populations"].loc[1, "n_cells"] = 3
        expected = "insufficient_cells"
    result = sg.get.cellphonedb(**inputs)
    r = row(result)
    assert expected in r.status and pd.isna(r.estimate) and r.cpdb_mean == 2


def test_observed_zero_can_be_retained_explicitly(inputs):
    inputs["means"].loc[0, "S|R"] = 0
    result = sg.get.cellphonedb(**inputs)
    assert row(result).estimate == 0


def test_cpdb_detection_threshold_is_strict(inputs):
    inputs["expression"].loc[5, "fraction_expressing"] = .1
    r = row(sg.get.cellphonedb(**inputs))
    assert "below_expression_threshold" in r.status and pd.isna(r.estimate)


@pytest.mark.parametrize("explicit_pairs", [False, True])
def test_empty_native_means_can_complete_explicit_legacy_universe(inputs, explicit_pairs):
    inputs["means"] = inputs["means"].iloc[:0].drop(columns=["S|R", "R|S"])
    if explicit_pairs:
        inputs["pairs"] = pd.DataFrame({"cell_type_a": ["S"], "cell_type_b": ["R"]})
    result = sg.get.cellphonedb(**inputs)
    out = result["interactions"]
    assert len(out) == (3 if explicit_pairs else 27) and set(out.id_cp_interaction) == {"I1", "I2", "I3"}
    assert out.cpdb_mean.isna().all() and out.estimate.isna().all()
    assert out.status.str.contains("upstream_unavailable").all()
    pd.testing.assert_frame_equal(result["input_tables"]["means"], inputs["means"])


@pytest.mark.parametrize("identity", ["donor_id", "pool_id"])
def test_legacy_context_and_provenance_identities_agree_or_fail(inputs, identity):
    value = "D::donor1" if identity == "donor_id" else inputs["context"][identity]
    inputs["context"][identity] = value
    inputs["provenance"][identity] = value
    result = sg.get.cellphonedb(**inputs)
    assert result["interactions"][identity].eq(value).all()
    assert result["metadata"]["provenance"][identity] == value
    inputs["provenance"][identity] = "D::conflicting"
    with pytest.raises(ValueError, match=identity):
        sg.get.cellphonedb(**inputs)


@pytest.mark.parametrize("mutation,match", [
    (lambda x: x["expression"].__setitem__("sample_id", "other::s1"), "sample_id"),
    (lambda x: x["populations"].__setitem__("state_id", ["D::same"] * 3), "state_id"),
    (lambda x: x["populations"].__setitem__("n_cells", [1.5, 40, 0]), "n_cells"),
    (lambda x: x["context"].__setitem__("sample_id", "s1"), "source-qualified"),
    (lambda x: x["expression"].__setitem__("pool_id", "D::wrongpool"), "pool_id"),
    (lambda x: x["means"].__setitem__("partner_a", ["simple:wrong", "complex:R"]), "partner_a"),
    (lambda x: x["means"].__setitem__("unknown|R", 2), "population pair"),
    (lambda x: x["expression"].__setitem__("fraction_expressing", 1.5), "out of bounds"),
    (lambda x: x["expression"].__setitem__("mean_expression", np.inf), "out of bounds"),
])
def test_invalid_joins_and_measurements_fail_closed(inputs, mutation, match):
    mutation(inputs)
    with pytest.raises(ValueError, match=match):
        sg.get.cellphonedb(**inputs)


def test_duplicate_keys_and_component_catalog(inputs):
    inputs["components"] = pd.concat([inputs["components"], inputs["components"].iloc[:1]])
    with pytest.raises(ValueError, match="duplicate"):
        sg.get.cellphonedb(**inputs)
    inputs["components"] = inputs["components"].iloc[:1]
    with pytest.raises(ValueError, match="membership"):
        sg.get.cellphonedb(**inputs)


def test_permutation_specificity_never_condition_inference(inputs):
    inputs["pvalues"] = pd.DataFrame({"id_cp_interaction": ["I2", "I1"],
                                      "S|R": [.4, .01], "R|S": [.02, .5]})
    with pytest.raises(ValueError, match="method2"):
        sg.get.cellphonedb(**inputs)
    inputs["provenance"]["method"] = "method2"
    result = sg.get.cellphonedb(**inputs)
    assert row(result).specificity_pvalue == .01
    assert result["metadata"]["pvalue_meaning"] == "cell_label_permutation_specificity"
    inputs["pvalues"] = inputs["pvalues"].iloc[:1]
    with pytest.raises(ValueError, match="exactly match"):
        sg.get.cellphonedb(**inputs)


def test_explicit_pair_selection_and_evidence_origin(inputs, tmp_path):
    inputs["pairs"] = pd.DataFrame({"cell_type_a": ["S"], "cell_type_b": ["R"]})
    inputs["provenance"]["measurement_type"] = "transferred_expression"
    path = tmp_path / "means.tsv"
    inputs["means"].to_csv(path, sep="\t", index=False)
    inputs["means"] = path
    result = sg.get.cellphonedb(**inputs)
    assert len(result["interactions"]) == 3
    assert result["metadata"]["provenance"]["measurement_type"] == "transferred_expression"
    assert len(result["metadata"]["source_sha256"]["means"]) == 64


def test_context_cannot_overwrite_scores(inputs):
    inputs["context"]["estimate"] = "invented"
    with pytest.raises(ValueError, match="exactly"):
        sg.get.cellphonedb(**inputs)


def test_original_file_receipts_agree_with_table_provenance(inputs, tmp_path):
    for name in ("populations", "expression"):
        path = tmp_path / (name + ".tsv")
        inputs[name].to_csv(path, sep="\t", index=False)
        inputs[name] = path
    result = sg.get.cellphonedb(**inputs)
    assert result["interactions"].attrs["provenance"] == result["provenance"]
    assert result["provenance"]["input_files"]["expression"]["kind"] == "file"


def test_pvalue_partner_identity_is_checked(inputs):
    inputs["provenance"]["method"] = "method2"
    inputs["pvalues"] = inputs["means"].copy()
    inputs["pvalues"][["S|R", "R|S"]] = .1
    inputs["pvalues"]["partner_a"] = "simple:wrong"
    with pytest.raises(ValueError, match="partner_a"):
        sg.get.cellphonedb(**inputs)

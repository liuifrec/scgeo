"""Identity, missingness, and evidence-boundary checks for the table join."""
import copy

import numpy as np
import pandas as pd
import pytest

from scgeo.get._communication_evidence import communication_evidence
from scgeo.get._cellphonedb import cellphonedb_results


def _tables():
    interactions = pd.DataFrame([
        dict(source_id="study", sample_id=sample, condition=condition,
             id_cp_interaction="CPI-1", cell_type_a="Myeloid", cell_type_b="Fibroblast",
             sender="Myeloid", receiver="Fibroblast", direction_status="a_to_b",
             partner_a="simple:L", partner_b="complex:R", mean=value,
             pvalue=pvalue, coverage_status=coverage, n_cells_a=count,
             n_cells_b=40, molecular_coverage_status="not_assessed")
        for sample, condition, value, pvalue, coverage, count in [
            ("s0", "control", 0.0, 1.0, "observed", 30),
            ("s1", "treated", 2.0, 0.02, "observed", 25),
            ("s2", "treated", np.nan, np.nan, "population_absent", 0),
        ]
    ])
    roster = pd.DataFrame([
        dict(source_id="study", sample_id=sample, condition=condition,
             contrast_id="late_vs_control", group0="control", group1="treated",
             donor_id=sample)
        for sample, condition in [("s0", "control"), ("s1", "treated"), ("s2", "treated")]
    ])
    effects = pd.DataFrame([
        dict(source_id="study", contrast_id="late_vs_control", state="Fibroblast",
             representation="documented_PCA", effect=1.25, ci_low=0.6, ci_high=1.8,
             evidence_source="scgeo.robust_shift", evidence_status="observed",
             group0="control", group1="treated")
    ])
    programs = pd.DataFrame([
        dict(source_id="study", sample_id=sample, condition=condition,
             state="Fibroblast", program="Response", value=value,
             evidence_source="supplied gene program v1", evidence_status="measured_RNA")
        for sample, condition, value in [("s0", "control", 0.3), ("s1", "treated", 0.8)]
    ])
    links = pd.DataFrame([
        dict(source_id="study", contrast_id="late_vs_control", receiver="Fibroblast",
             id_cp_interaction="CPI-1", program="Response",
             link_source="predeclared candidate association", link_evidence_status="cooccurrence")
    ])
    return dict(interactions=interactions, sample_contrasts=roster,
                state_effects=effects, programs=programs, links=links)


def test_join_preserves_measured_zero_unavailable_and_original_statistics():
    inputs = _tables()
    out = communication_evidence(**inputs).set_index("sample_id")
    assert out.loc["s0", "mean"] == 0
    assert out.loc["s0", "pvalue"] == 1
    assert out.loc["s1", "pvalue"] == 0.02
    assert pd.isna(out.loc["s2", "mean"])
    assert pd.isna(out.loc["s2", "pvalue"])
    assert out.loc["s2", "n_cells_a"] == 0
    assert out.loc["s2", "coverage_status"] == "population_absent"
    assert out.loc["s2", "program_join_status"] == "program_unavailable"
    assert pd.isna(out.loc["s2", "program_value"])
    assert (out["geometry_effect"] == 1.25).all()
    assert (out["link_evidence_status"] == "cooccurrence").all()
    assert (out["molecular_coverage_status"] == "not_assessed").all()
    assert out.attrs["audit"]["output_rows"] == 3
    assert "no donor-level test" in out.attrs["inference"]


def test_inputs_and_provenance_are_not_mutated():
    inputs = _tables()
    inputs["interactions"].attrs["provenance"] = {"database": {"version": "5.0.0"}}
    before = copy.deepcopy(inputs)
    out = communication_evidence(**inputs)
    for name, frame in inputs.items():
        pd.testing.assert_frame_equal(frame, before[name])
        assert frame.attrs == before[name].attrs
    out.attrs["input_provenance"]["interactions"]["provenance"]["database"]["version"] = "changed"
    assert inputs["interactions"].attrs["provenance"]["database"]["version"] == "5.0.0"


def test_categorical_anndata_roster_state_and_program_keys_join_without_extra_rows():
    inputs = _tables()
    expected = communication_evidence(**inputs)
    # AnnData H5AD roundtrips commonly turn string columns into categoricals.
    # Unused categories must neither break validation nor fabricate observations.
    for frame in inputs.values():
        for column in frame:
            present = frame[column].dropna()
            if len(present) and all(isinstance(value, str) for value in present):
                frame[column] = pd.Categorical(frame[column]).add_categories(["unused_category"])
    actual = communication_evidence(**inputs)
    assert len(actual) == len(expected) == 3
    columns = ["source_id", "sample_id", "condition", "receiver", "program",
               "link_status", "program_join_status", "geometry_join_status"]
    pd.testing.assert_frame_equal(actual[columns].astype(object), expected[columns].astype(object))
    numeric = ["mean", "pvalue", "program_value", "geometry_effect"]
    pd.testing.assert_frame_equal(actual[numeric], expected[numeric])
    assert actual.attrs["audit"]["samples_without_interactions"] == []


def test_categorical_molecular_roles_with_reverse_and_unresolved_rows():
    inputs = _tables()
    raw = inputs["interactions"]
    raw.loc[1, ["id_cp_interaction", "direction_status", "sender", "receiver"]] = [
        "CPI-2", "b_to_a", "Fibroblast", "Myeloid"]
    raw.loc[2, ["id_cp_interaction", "direction_status", "sender", "receiver"]] = [
        "CPI-3", "unresolved", None, None]
    raw["sender_partner"] = ["simple:L", "complex:R", None]
    raw["receiver_partner"] = ["complex:R", "simple:L", None]
    raw["ligand_partner"] = raw.sender_partner
    raw["receptor_partner"] = raw.receiver_partner
    expected = communication_evidence(**inputs)
    for frame in inputs.values():
        for column in frame:
            known = frame[column].dropna()
            if len(known) and known.map(lambda value: isinstance(value, str)).all():
                frame[column] = pd.Categorical(frame[column]).add_categories(["unused_" + column])
    original = copy.deepcopy(inputs)
    actual = communication_evidence(**inputs)
    pd.testing.assert_frame_equal(actual.astype(object), expected.astype(object))
    assert actual.loc[1, "receiver"] == "Myeloid"
    assert actual.loc[1, "program_join_status"] == "not_linked"
    assert pd.isna(actual.loc[2, "ligand_partner"])
    for key in inputs:
        pd.testing.assert_frame_equal(inputs[key], original[key])


def test_multiple_actual_importer_outputs_join_with_provenance_columns():
    inputs = _tables()
    wide = pd.DataFrame({
        "id_cp_interaction": ["CPI-1"], "interacting_pair": ["L_R"],
        "partner_a": ["simple:L"], "partner_b": ["complex:R"],
        "gene_a": ["L"], "gene_b": [np.nan],
        "receptor_a": [False], "receptor_b": [True],
        "directionality": ["Ligand-Receptor"], "Myeloid|Fibroblast": [0.0],
    })
    imports = []
    for sample, condition, mean in [("s0", "control", 0.0), ("s1", "treated", 2.0)]:
        current = wide.copy()
        current["Myeloid|Fibroblast"] = mean
        imports.append(cellphonedb_results(
            current, source_id="study", sample_id=sample, condition=condition,
            method="analysis", method_version="5.0.1", database_version="5.0.0",
            normalization="log1p_per10k",
        )["interactions"])
    inputs["interactions"] = pd.concat(imports, ignore_index=True)
    out = communication_evidence(**inputs)
    assert out["mean"].tolist() == [0.0, 2.0]
    assert out["program_value"].tolist() == [0.3, 0.8]
    assert out.database_version.eq("5.0.0").all()
    assert out.normalization.eq("log1p_per10k").all()
    assert out.molecular_coverage_status.eq("not_assessed").all()
    assert out.coverage_status.eq("coverage_unknown").all()
    assert out.pvalue.isna().all()


def test_same_sample_names_across_sources_do_not_cross_join():
    inputs = _tables()
    for name, frame in list(inputs.items()):
        second = frame.copy()
        second["source_id"] = "second_study"
        if name == "programs":
            second["value"] += 100
        if name == "state_effects":
            second["effect"] = 20
        if name == "links":
            second["link_evidence_status"] = "external_prior"
        inputs[name] = pd.concat([frame, second], ignore_index=True)
    out = communication_evidence(**inputs)
    assert len(out) == 6
    first = out[out.source_id == "study"].set_index("sample_id")
    second = out[out.source_id == "second_study"].set_index("sample_id")
    assert first.loc["s1", "program_value"] == 0.8
    assert second.loc["s1", "program_value"] == 100.8
    assert (second.geometry_effect == 20).all()
    assert (first.geometry_effect == 1.25).all()


@pytest.mark.parametrize("column,original,replacement", [
    ("partner_b", "complex:R", "complex:DIFFERENT_RECEPTOR"),
    ("gene_a", "L", "DIFFERENT_LIGAND"),
    ("interacting_pair", "L_R", "DIFFERENT_PAIR"),
    ("directionality", "Ligand-Receptor", "Receptor-Receptor"),
])
def test_same_interaction_id_cannot_change_molecular_meaning(column, original, replacement):
    inputs = _tables()
    inputs["interactions"][column] = original
    inputs["interactions"].loc[1, column] = replacement
    with pytest.raises(ValueError, match=f"molecular identity contains conflicting {column}"):
        communication_evidence(**inputs)


def test_missing_molecular_annotations_are_not_silently_borrowed_from_another_run():
    inputs = _tables()
    inputs["interactions"]["gene_a"] = "L"
    inputs["interactions"].loc[1, "gene_a"] = None
    with pytest.raises(ValueError, match="molecular identity contains conflicting gene_a"):
        communication_evidence(**inputs)


def test_database_versions_cannot_be_mixed_within_one_source():
    inputs = _tables()
    inputs["interactions"]["database_version"] = "5.0.0"
    inputs["interactions"].loc[1, "database_version"] = "different_database"
    with pytest.raises(ValueError, match="database context contains conflicting database_version"):
        communication_evidence(**inputs)


@pytest.mark.parametrize("column", ["method", "method_version", "normalization"])
def test_contrast_cannot_mix_incompatible_run_contexts(column):
    inputs = _tables()
    inputs["interactions"][column] = "shared_context"
    inputs["interactions"].loc[1, column] = "incompatible_context"
    with pytest.raises(ValueError, match=f"contrast context contains conflicting {column}"):
        communication_evidence(**inputs)


def test_separately_qualified_sources_preserve_distinct_databases_and_definitions():
    inputs = _tables()
    inputs["interactions"]["database_version"] = "database_A"
    inputs["interactions"]["normalization"] = "normalization_A"
    for name, frame in list(inputs.items()):
        second = frame.copy()
        second["source_id"] = "other_database_analysis"
        if name == "interactions":
            second["partner_b"] = "complex:OTHER_RECEPTOR"
            second["database_version"] = "database_B"
            second["normalization"] = "normalization_B"
        inputs[name] = pd.concat([frame, second], ignore_index=True)
    out = communication_evidence(**inputs)
    assert len(out) == 6
    assert out[out.source_id == "study"].database_version.eq("database_A").all()
    assert out[out.source_id == "other_database_analysis"].partner_b.eq("complex:OTHER_RECEPTOR").all()


@pytest.mark.parametrize("name", ["interactions", "sample_contrasts", "state_effects", "programs", "links"])
def test_duplicate_keys_fail_without_silent_row_multiplication(name):
    inputs = _tables()
    inputs[name] = pd.concat([inputs[name], inputs[name].iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate keys"):
        communication_evidence(**inputs)


def test_one_sample_can_be_explicit_member_of_multiple_contrasts():
    inputs = _tables()
    for name in ("sample_contrasts", "state_effects", "links"):
        extra = inputs[name].copy()
        extra["contrast_id"] = "sensitivity"
        if name == "state_effects":
            extra["effect"] = 2.5
        inputs[name] = pd.concat([inputs[name], extra], ignore_index=True)
    out = communication_evidence(**inputs)
    assert len(out) == 6
    assert out.groupby("sample_id").size().to_dict() == {"s0": 2, "s1": 2, "s2": 2}
    assert (out[out.contrast_id == "late_vs_control"].geometry_effect == 1.25).all()
    assert (out[out.contrast_id == "sensitivity"].geometry_effect == 2.5).all()
    assert out.attrs["audit"]["contrast_membership_rows"] == 6


def test_multiple_explicit_program_links_expand_only_the_intended_interaction():
    inputs = _tables()
    another_link = inputs["links"].copy()
    another_link["program"] = "Not measured"
    inputs["links"] = pd.concat([inputs["links"], another_link], ignore_index=True)
    out = communication_evidence(**inputs)
    assert len(out) == 6
    unmatched = out[out.program == "Not measured"]
    assert unmatched.program_value.isna().all()
    assert (unmatched.program_join_status == "program_unavailable").all()
    assert (out.geometry_join_status == "joined").all()


def test_missing_link_does_not_assign_program_from_receiver_label():
    inputs = _tables()
    inputs["links"] = inputs["links"].iloc[:0]
    out = communication_evidence(**inputs)
    assert len(out) == 3
    assert out.program.isna().all()
    assert out.program_value.isna().all()
    assert (out.link_status == "no_explicit_link").all()
    assert (out.program_join_status == "not_linked").all()
    assert (out.geometry_join_status == "joined").all()


def test_missing_geometry_stays_unavailable_with_no_false_zero():
    inputs = _tables()
    inputs["state_effects"] = inputs["state_effects"].iloc[:0]
    out = communication_evidence(**inputs)
    assert out.geometry_effect.isna().all()
    assert (out.geometry_join_status == "geometry_unavailable").all()
    assert out.loc[1, "program_value"] == 0.8


def test_unresolved_direction_is_retained_without_receiver_program():
    inputs = _tables()
    inputs["interactions"].loc[0, ["sender", "receiver"]] = None
    inputs["interactions"].loc[0, "direction_status"] = "unresolved"
    inputs["interactions"].loc[0, "id_cp_interaction"] = "CPI-unresolved"
    out = communication_evidence(**inputs)
    assert len(out) == 3
    assert out.loc[0, "link_status"] == "direction_unresolved"
    assert out.loc[0, "geometry_join_status"] == "direction_unresolved"
    assert pd.isna(out.loc[0, "program_value"])
    assert pd.isna(out.loc[0, "geometry_effect"])
    assert out.loc[0, "mean"] == 0


def test_inconsistent_direction_annotations_fail():
    inputs = _tables()
    inputs["interactions"].loc[0, "direction_status"] = "b_to_a"
    with pytest.raises(ValueError, match="conflicting direction_status|Direction status conflicts"):
        communication_evidence(**inputs)


@pytest.mark.parametrize("name", ["interactions", "programs"])
def test_condition_mismatch_cannot_be_joined_to_a_sample(name):
    inputs = _tables()
    inputs[name].loc[0, "condition"] = "irrelevant_condition"
    with pytest.raises(ValueError, match="condition labels absent"):
        communication_evidence(**inputs)


def test_same_source_sample_cannot_change_condition_across_contrasts():
    inputs = _tables()
    extra = inputs["sample_contrasts"].iloc[[0]].copy()
    extra["contrast_id"] = "second_contrast"
    extra["condition"] = "treated"
    inputs["sample_contrasts"] = pd.concat([inputs["sample_contrasts"], extra], ignore_index=True)
    with pytest.raises(ValueError, match="condition mapping has duplicate keys"):
        communication_evidence(**inputs)


def test_donor_identity_cannot_change_for_the_same_source_sample():
    inputs = _tables()
    extra = inputs["sample_contrasts"].iloc[[0]].copy()
    extra["contrast_id"] = "second_contrast"
    extra["donor_id"] = "different_donor"
    inputs["sample_contrasts"] = pd.concat([inputs["sample_contrasts"], extra], ignore_index=True)
    with pytest.raises(ValueError, match="donor_id mapping has duplicate keys"):
        communication_evidence(**inputs)


def test_geometry_group_labels_must_match_declared_contrast():
    inputs = _tables()
    inputs["state_effects"][["group0", "group1"]] = ["treated", "control"]
    with pytest.raises(ValueError, match="group definitions"):
        communication_evidence(**inputs)


def test_roster_rejects_inconsistent_or_irrelevant_group_definitions():
    inputs = _tables()
    inputs["sample_contrasts"].loc[1, "group1"] = "different_label"
    with pytest.raises(ValueError, match="group definitions"):
        communication_evidence(**inputs)
    inputs = _tables()
    inputs["sample_contrasts"]["condition"] = "outside"
    with pytest.raises(ValueError, match="condition outside"):
        communication_evidence(**inputs)


def test_pooled_sample_identity_and_unknown_roster_samples_fail():
    inputs = _tables()
    inputs["interactions"].loc[0, "sample_id"] = None
    with pytest.raises(ValueError, match="sample_id contains missing"):
        communication_evidence(**inputs)
    inputs = _tables()
    inputs["interactions"].loc[0, "sample_id"] = "unlisted"
    with pytest.raises(ValueError, match="absent from sample_contrasts"):
        communication_evidence(**inputs)


def test_roster_samples_without_interactions_are_audited_never_zero_filled():
    inputs = _tables()
    inputs["interactions"] = inputs["interactions"].iloc[:2]
    out = communication_evidence(**inputs)
    assert len(out) == 2
    assert out.attrs["audit"]["samples_without_interactions"] == [
        dict(source_id="study", sample_id="s2", condition="treated")
    ]


def test_prefix_collision_is_rejected_instead_of_changing_source_column():
    inputs = _tables()
    inputs["interactions"]["geometry_effect"] = 999
    with pytest.raises(ValueError, match="overwrite existing columns"):
        communication_evidence(**inputs)


def test_link_prefix_collision_is_rejected():
    inputs = _tables()
    inputs["links"]["citation"] = "a"
    inputs["links"]["link_citation"] = "b"
    with pytest.raises(ValueError, match="collide after the link_ prefix"):
        communication_evidence(**inputs)


def test_empty_interaction_table_keeps_schema_and_records_all_unobserved_samples():
    inputs = _tables()
    inputs["interactions"] = inputs["interactions"].iloc[:0]
    out = communication_evidence(**inputs)
    assert out.empty
    assert {"geometry_effect", "program_value", "mean", "pvalue"} <= set(out.columns)
    assert len(out.attrs["audit"]["samples_without_interactions"]) == 3


def test_reconciliation_rejects_cross_donor_and_molecular_role_swaps():
    inputs = _tables()
    inputs["interactions"]["donor_id"] = ["s0", "s2", "s2"]
    with pytest.raises(ValueError, match="donor_id"):
        communication_evidence(**inputs)
    inputs = _tables()
    inputs["interactions"]["ligand_partner"] = "complex:R"
    with pytest.raises(ValueError, match="ligand_partner"):
        communication_evidence(**inputs)


def test_receiver_program_is_not_taken_from_sender_or_other_condition():
    inputs = _tables()
    inputs["programs"]["state"] = "Myeloid"
    result = communication_evidence(**inputs)
    assert result.program_value.isna().all()
    assert result.program_join_status.eq("program_unavailable").all()
    inputs["programs"].loc[0, "condition"] = "treated"
    with pytest.raises(ValueError, match="condition"):
        communication_evidence(**inputs)

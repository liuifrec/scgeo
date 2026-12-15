"""Direction, role, missingness and compatibility regressions shared by both studies."""
import numpy as np
import pandas as pd
import pytest

from scgeo.get import cellphonedb_results


def parse(table, **kwargs):
    return cellphonedb_results(table, source_id="D", sample_id="D::donor1::ctrl",
        donor_id="D::donor1", condition="ctrl", method="analysis", method_version="5.0.1",
        database_version="5.0.0", normalization="log1p(CP10k)", **kwargs)


@pytest.mark.parametrize("a,b", [(False, True), (False, False), (True, True), (True, False)])
def test_v5_annotation_resolves_molecular_and_cellular_roles_together(a, b):
    native = pd.DataFrame(dict(id_cp_interaction=["I"], interacting_pair=["label_not_parsed"],
        partner_a=["complex:ligand_with_underscores"], partner_b=["simple:R"],
        receptor_a=[a], receptor_b=[b], **{"S|R": [3.], "R|S": [7.], "S|S": [2.]}))
    catalog = native.drop(columns=["S|R", "R|S", "S|S"]).assign(directionality="Ligand-Receptor")
    result = parse(native, interaction_catalog=catalog, provenance={"database_sha256": "a" * 64})
    out = result["interactions"]
    assert out.sender.tolist() == ["S", "R", "S"]
    assert out.receiver.tolist() == ["R", "S", "S"]
    assert out["mean"].tolist() == [3., 7., 2.]
    assert out.ligand_partner.eq("complex:ligand_with_underscores").all()
    assert out.receptor_partner.eq("simple:R").all()
    assert out.direction_status.eq("a_to_b").all()
    assert out.direction_basis.eq("cpdb_directionality").all()
    assert out.directionality_source.eq("interaction_catalog").all()
    assert out.population_pair_type.iloc[-1] == "same-population"
    assert "directionality" not in native and "directionality" not in result["input_tables"]["means"]
    assert out.donor_id.eq("D::donor1").all()


@pytest.mark.parametrize("annotation,expected", [(None, "b_to_a"), ("Adhesion-Adhesion", "unresolved"),
                                                   ("Receptor-Receptor", "unresolved"), ("unknown", "unresolved")])
def test_legacy_fallback_only_for_missing_annotation(annotation, expected):
    native = pd.DataFrame(dict(id_cp_interaction=["I"], interacting_pair=["L_R"], partner_a=["simple:A"],
        partner_b=["simple:B"], receptor_a=[True], receptor_b=[False], directionality=[annotation], **{"S|R": [0.]}))
    out = parse(native)["interactions"].iloc[0]
    assert out.direction_status == expected and out["mean"] == 0
    if expected == "unresolved":
        assert pd.isna(out.sender) and pd.isna(out.receiver) and pd.isna(out.ligand_partner)
    else:
        assert out.sender == "R" and out.receiver == "S" and out.direction_basis == "single_receptor_annotation"


def test_sided_coverage_uses_correct_population_and_keeps_missing_distinct():
    table = pd.DataFrame(dict(id_cp_interaction=["I"], interacting_pair=["L_R"], partner_a=["simple:L"],
        partner_b=["complex:R"], directionality=["Ligand-Receptor"], **{"S|R": [4.], "R|S": [4.]}))
    coverage = pd.DataFrame(dict(cell_type=pd.Categorical(["S", "R"], categories=["S", "R", "unused"]),
                                 n_cells=[30, 30], measurement_status=["observed"] * 2))
    members = pd.DataFrame(dict(partner=["simple:L", "complex:R", "complex:R"], gene=["L", "R1", "R2"]))
    measured = pd.DataFrame(dict(cell_type=["S", "R", "R", "S", "S"], gene=["L", "R1", "R2", "R1", "R2"],
        mean_expression=[1., 1., 1., 9., 9.], fraction_expressing=[.5, .5, np.nan, .9, .9]))
    result = parse(table, components=members, expression=measured, population_coverage=coverage,
                   expression_threshold=.1, min_cells=20)
    out = result["interactions"]
    assert out.estimate.isna().all() and out["mean"].eq(4).all()
    assert out.iloc[0].receptor_n_measured_subunits == 1
    assert out.iloc[0].ligand_n_measured_subunits == 1
    assert out.iloc[1].ligand_n_measured_subunits == 0
    assert "component_unmeasured" in out.iloc[0].receptor_subunit_status
    assert len(result["components"]) == 6  # unused category is not an observed population
    measured["sample_id"] = "D::donor2::ctrl"
    with pytest.raises(ValueError, match="sample_id"):
        parse(table, components=members, expression=measured, population_coverage=coverage, expression_threshold=.1)


def test_file_side_annotations_do_not_turn_false_into_truthy_strings(tmp_path):
    table = pd.DataFrame(dict(id_cp_interaction=["I"], interacting_pair=["L_R"],
        partner_a=["simple:L"], partner_b=["simple:R"], directionality=["Ligand-Receptor"],
        secreted_a=[False], secreted_b=[False], transmembrane_a=[True], transmembrane_b=[True],
        **{"S|R": [1.]}))
    path = tmp_path / "native.tsv"
    table.to_csv(path, sep="\t", index=False)
    result = parse(path)
    row = result["interactions"].iloc[0]
    assert row.ligand_secreted is False and row.receptor_secreted is False
    assert row.ligand_transmembrane is True and row.receptor_transmembrane is True
    assert result["input_tables"]["means"].secreted_a.iloc[0] == "False"

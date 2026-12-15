"""Direction, role, missingness and compatibility regressions shared by both studies."""
import numpy as np
import pandas as pd
import pytest

from scgeo.get import cellphonedb_results


def parse(table, **kwargs):
    return cellphonedb_results(table, source_id="D", sample_id="D::donor1::ctrl",
        donor_id="D::donor1", condition="ctrl", method="analysis", method_version="5.0.1",
        database_version="5.0.0", normalization="log1p(CP10k)", **kwargs)


@pytest.mark.parametrize("column", [f"{name}_{side}" for name in (
    "required_subunits", "measured_subunits", "supported_subunits", "min_fraction",
    "state_id", "support_status") for side in ("a", "b")])
def test_generated_side_coverage_columns_cannot_overwrite_native_metadata(column):
    table = pd.DataFrame(dict(id_cp_interaction=["I"], interacting_pair=["L_R"],
        partner_a=["simple:L"], partner_b=["simple:R"], **{"S|R": [1.], column: ["claimed"]}))
    with pytest.raises(ValueError, match="reserved output column"):
        parse(table)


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


def test_categorical_native_catalog_completion_uses_labels_without_changing_inputs():
    native = pd.DataFrame(dict(id_cp_interaction=["I"], partner_a=["simple:L"],
        partner_b=["simple:R"], directionality=["Ligand-Receptor"], **{"S|R": [0.]}))
    catalog = pd.concat([native.drop(columns="S|R"), pd.DataFrame(dict(
        id_cp_interaction=["J"], partner_a=["complex:L2"], partner_b=["complex:R2"],
        directionality=["Adhesion-Adhesion"]))], ignore_index=True)
    for frame in (native, catalog):
        for column in frame.select_dtypes(include="object"):
            frame[column] = pd.Categorical(frame[column]).add_categories(["unused"])
    before = {"means": native.copy(deep=True), "interaction_catalog": catalog.copy(deep=True)}
    result = parse(native, interaction_catalog=catalog)
    out = result["interactions"].set_index("id_cp_interaction")
    assert list(out.index) == ["I", "J"]
    assert out.loc["I", "mean"] == 0 and pd.isna(out.loc["J", "mean"])
    assert out.loc["J", "partner_a"] == "complex:L2"
    assert out.loc["J", "direction_status"] == "unresolved" and pd.isna(out.loc["J", "sender"])
    for name, frame in before.items():
        pd.testing.assert_frame_equal(result["input_tables"][name], frame)
    pd.testing.assert_frame_equal(native, before["means"])
    pd.testing.assert_frame_equal(catalog, before["interaction_catalog"])


@pytest.mark.parametrize("score", ["mean", "pvalue", "significant_mean", "interaction_score"])
@pytest.mark.parametrize("status,count", [("absent", 0), ("unmeasured", np.nan)])
def test_unselected_native_population_contradiction_is_still_rejected(score, status, count):
    native = pd.DataFrame(dict(id_cp_interaction=["I"], interacting_pair=["L_R"],
        partner_a=["simple:L"], partner_b=["simple:R"], **{"S|R": [1.], "Absent|R": [np.nan]}))
    optional = {}
    if score == "mean":
        native["Absent|R"] = 0.
    else:
        table = native[["id_cp_interaction", "S|R", "Absent|R"]].copy()
        table["Absent|R"] = 0.  # Even zero is a reported upstream value.
        optional[{"pvalue": "pvalues", "significant_mean": "significant_means",
                  "interaction_score": "interaction_scores"}[score]] = table
    kwargs = dict(source_id="D", sample_id="D::sample", condition="ctrl", method="statistical_analysis",
        method_version="5", database_version="5", normalization="log1p(CP10k)",
        population_coverage=pd.DataFrame(dict(cell_type=["S", "R", "Absent"],
            n_cells=[30, 30, count], measurement_status=["observed", "observed", status])),
        population_pairs=pd.DataFrame(dict(cell_type_a=["S"], cell_type_b=["R"])), **optional)
    with pytest.raises(ValueError, match="absent or unmeasured"):
        cellphonedb_results(native, **kwargs)


@pytest.mark.parametrize("identity", ["donor_id", "pool_id"])
@pytest.mark.parametrize("explicit", [False, True])
def test_legacy_provenance_identity_is_resolved_before_coverage(identity, explicit):
    native = pd.DataFrame(dict(id_cp_interaction=["I"], interacting_pair=["L_R"],
        partner_a=["simple:L"], partner_b=["simple:R"], **{"S|R": [0.]}))
    identity_value = "D::biological1" if identity == "donor_id" else "D::sequencing_pool"
    provenance = {identity: identity_value, "database_sha256": "b" * 64}
    coverage = pd.DataFrame(dict(cell_type=["S", "R"], n_cells=[30, 30],
        measurement_status=["observed", "observed"]))
    coverage[identity] = identity_value
    kw = {identity: identity_value} if explicit else {}
    result = cellphonedb_results(native, source_id="D", sample_id="D::aliquot", condition="ctrl",
        method="analysis", method_version="5", database_version="5", normalization="log1p(CP10k)",
        provenance=provenance, population_coverage=coverage, **kw)
    assert result["provenance"][identity] == identity_value
    assert result["interactions"][identity].eq(identity_value).all()
    assert provenance == {identity: identity_value, "database_sha256": "b" * 64}
    with pytest.raises(ValueError, match=identity):
        cellphonedb_results(native, source_id="D", sample_id="D::aliquot", condition="ctrl",
            method="analysis", method_version="5", database_version="5", normalization="log1p(CP10k)",
            provenance=provenance, **{identity: "D::different"})


@pytest.mark.parametrize("missing", ["catalog", "pairs", "catalog_rows"])
def test_empty_native_without_a_valid_planned_universe_fails(missing):
    native = pd.DataFrame(columns=["id_cp_interaction", "partner_a", "partner_b"])
    catalog = pd.DataFrame(dict(id_cp_interaction=["I"], partner_a=["simple:L"], partner_b=["simple:R"]))
    pairs = pd.DataFrame(dict(cell_type_a=["S"], cell_type_b=["R"]))
    coverage = pd.DataFrame(dict(cell_type=["S", "R"], n_cells=[30, 30], measurement_status=["observed"] * 2))
    kwargs = dict(interaction_catalog=catalog, population_pairs=pairs, population_coverage=coverage)
    if missing == "catalog_rows":
        kwargs["interaction_catalog"] = catalog.iloc[:0]
    else:
        del kwargs[{"catalog": "interaction_catalog", "pairs": "population_pairs"}[missing]]
    with pytest.raises(ValueError):
        parse(native, **kwargs)

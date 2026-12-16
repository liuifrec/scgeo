"""Join separately defined communication, program, and state evidence."""
from __future__ import annotations

from copy import deepcopy

import pandas as pd


_SAMPLE = ["source_id", "sample_id", "condition"]
_CONTRAST = ["source_id", "contrast_id"]
_INTERACTION = _SAMPLE + ["id_cp_interaction", "cell_type_a", "cell_type_b"]
_LINK = _CONTRAST + ["receiver", "id_cp_interaction"]


def _table(value, name, required):
    if not isinstance(value, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")
    if not value.columns.is_unique or not all(isinstance(c, str) for c in value.columns):
        raise ValueError(f"{name} must have unique string column names.")
    missing = sorted(set(required) - set(value.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}.")
    frame = value.copy(deep=True)
    # Molecular-role columns participate in where/fillna comparisons too, not
    # only join keys. Compare observed label values, never category vocabularies.
    for column in frame:
        if isinstance(frame[column].dtype, pd.CategoricalDtype):
            frame[column] = frame[column].astype(object)
    # pandas may compare attrs during a merge. Provenance is retained separately.
    frame.attrs = {}
    return frame


def _text(frame, columns, name, nullable=()):
    for col in columns:
        values = frame[col]
        if col not in nullable and values.isna().any():
            raise ValueError(f"{name}.{col} contains missing identifiers or provenance.")
        present = values[values.notna()]
        if not all(isinstance(value, str) and bool(value.strip()) for value in present):
            raise ValueError(f"{name}.{col} must contain nonempty strings.")
        # Compare label values across tables, not potentially different
        # categorical vocabularies. Only the private input copy is changed.
        if isinstance(values.dtype, pd.CategoricalDtype):
            frame[col] = values.astype(object)


def _unique(frame, keys, name):
    if frame.duplicated(keys, keep=False).any():
        raise ValueError(f"{name} has duplicate keys {keys}; joins must not multiply evidence silently.")


def _known(frame, keys, reference, name, reference_name):
    if frame.empty:
        return
    matched = frame[keys].drop_duplicates().merge(
        reference[keys].drop_duplicates(), on=keys, how="left", indicator=True,
        validate="one_to_one",
    )
    if (matched["_merge"] == "left_only").any():
        raise ValueError(f"{name} has identifiers or condition labels absent from {reference_name}.")


def _no_overlap(left, right, keys, name):
    duplicate = sorted((set(left.columns) & set(right.columns)) - set(keys))
    if duplicate:
        raise ValueError(f"{name} would overwrite existing columns: {duplicate}.")


def _consistent_metadata(frame, keys, columns, name):
    for col in columns:
        if col not in frame:
            continue
        values = frame[keys + [col]].copy()
        # A missing annotation is not silently replaced by another run's
        # annotation. Normalize missing sentinels solely for equality checks.
        values[col] = values[col].astype(object).where(values[col].notna(), None)
        try:
            distinct = values.groupby(keys, sort=False, dropna=False)[col].nunique(dropna=False)
        except TypeError as exc:
            raise ValueError(f"{name}.{col} must contain scalar metadata.") from exc
        if (distinct > 1).any():
            raise ValueError(f"{name} contains conflicting {col} within {keys}.")


def communication_evidence(
    interactions,
    *,
    sample_contrasts,
    state_effects,
    programs,
    links,
):
    """Join source-qualified communication, receiver programs, and state effects.

    This function validates identity and join cardinality. It computes no new
    effect, significance test, combined score, or receptor-to-program inference.
    All supplied interaction rows are retained, including unresolved direction,
    unavailable measurements, and measured zeros.

    Parameters
    ----------
    interactions : pandas.DataFrame
        The long ``interactions`` table from ``cellphonedb_results``. Required
        columns are ``source_id``, ``sample_id``, ``condition``,
        ``id_cp_interaction``, ``cell_type_a``, ``cell_type_b``, ``sender``, and
        ``receiver``. The first six columns uniquely identify a row. Sender and
        receiver may be missing together for unresolved interactions. Identified
        biological samples are required; pooled results cannot be assigned
        artificial sample IDs to create replication. All input columns survive.
        When supplied, partner/gene/direction metadata must be consistent for
        each source and interaction ID, including missingness. Database versions
        must be consistent within a source. Method, method version, and
        normalization must be consistent within each source and contrast.
        Deliberate comparisons of different databases require separate source
        qualifiers; this function does not equate their interaction identifiers.
    sample_contrasts : pandas.DataFrame
        Explicit sample membership with ``source_id``, ``sample_id``,
        ``condition``, ``contrast_id``, ``group0``, and ``group1``. Each source and
        sample identifies exactly one condition and may occur once in each of
        several contrasts. Condition labels must equal one declared group.
        Group definitions are consistent within each source and contrast.
        Optional columns, such as donor or paired-subject identity, are retained
        with a ``sample_`` prefix. No donor pairing or replication is inferred.
    state_effects : pandas.DataFrame
        One row per ``source_id``, ``contrast_id``, ``state``, with
        ``representation``, ``evidence_source``, and ``evidence_status``.
        Other columns, such as effect, uncertainty, coverage, or result status,
        are retained with a ``geometry_`` prefix. If ``group0`` and ``group1``
        are supplied, both must agree with the sample roster. Different
        representations must be reported in separate calls or an explicit
        precomputed representation-sensitivity summary; their effects are not
        combined here.
    programs : pandas.DataFrame
        One row per ``source_id``, ``sample_id``, ``condition``, ``state``, and
        ``program``, with ``evidence_source`` and ``evidence_status``. Additional
        columns, such as value, member coverage, or unavailable reason, receive
        a ``program_`` prefix. State names must use the same annotation as the
        resolved receiver. Missing program rows stay unavailable.
    links : pandas.DataFrame
        Explicit candidate links with ``source_id``, ``contrast_id``,
        ``receiver``, ``id_cp_interaction``, ``program``, ``link_source``, and
        ``link_evidence_status``. One interaction may have several program links;
        each full key must be unique. Links apply to eligible incoming sender
        populations in that source/contrast. Use a clearly labeled cooccurrence
        source/status when no receptor-to-program prior exists. This function
        never invents a pathway relationship from a shared receiver label.

    Returns
    -------
    pandas.DataFrame
        Interaction rows expanded only by declared contrast membership and
        explicit program links. Original communication values are unchanged.
        Added ``link_status``, ``program_join_status``, and
        ``geometry_join_status`` describe table availability, not biological
        support or statistical significance. ``attrs['audit']`` records row
        counts and roster samples with no imported interactions. No absent
        interaction is fabricated: supply explicit unavailable rows upstream
        when a planned population/interaction was not estimable. An absent row
        in a thresholded source must not be interpreted as zero expression.
        ``attrs['inference']`` states the interpretation boundary.

    Notes
    -----
    Input keys and provenance are nonempty strings. Source qualifiers are
    required even when sample names coincide across studies. CPDB cell-label
    permutation p-values retain their original meaning; this join does not
    turn them into donor-level or condition-comparison p-values. A joined prior
    and an expression-derived program are not independent validation of a
    displacement defined from the same RNA measurements.
    """
    raw = _table(interactions, "interactions", _INTERACTION + ["sender", "receiver"])
    roster_keys = _SAMPLE + ["contrast_id", "group0", "group1"]
    roster = _table(sample_contrasts, "sample_contrasts", roster_keys)
    effect_keys = _CONTRAST + ["state"]
    effects = _table(
        state_effects, "state_effects",
        effect_keys + ["representation", "evidence_source", "evidence_status"],
    )
    program_keys = _SAMPLE + ["state", "program"]
    activity = _table(
        programs, "programs", program_keys + ["evidence_source", "evidence_status"],
    )
    link_keys = _LINK + ["program"]
    priors = _table(links, "links", link_keys + ["link_source", "link_evidence_status"])

    _text(raw, _INTERACTION + ["sender", "receiver"], "interactions", ("sender", "receiver"))
    _text(roster, roster_keys, "sample_contrasts")
    _text(effects, effect_keys + ["representation", "evidence_source", "evidence_status"], "state_effects")
    _text(activity, program_keys + ["evidence_source", "evidence_status"], "programs")
    _text(priors, link_keys + ["link_source", "link_evidence_status"], "links")
    _unique(raw, _INTERACTION, "interactions")
    _unique(roster, ["source_id", "sample_id", "contrast_id"], "sample_contrasts")
    _unique(effects, effect_keys, "state_effects")
    _unique(activity, program_keys, "programs")
    _unique(priors, link_keys, "links")
    _consistent_metadata(
        raw, ["source_id", "id_cp_interaction"],
        ["partner_a", "partner_b", "interacting_pair", "gene_a", "gene_b",
         "receptor_a", "receptor_b", "directionality", "direction_status", "direction_basis"],
        "interactions molecular identity",
    )
    for context in ("database_version", "method", "method_version", "normalization"):
        if context in raw:
            _text(raw, [context], "interactions")
    _consistent_metadata(raw, ["source_id"], ["database_version"], "interactions database context")

    if (raw["sender"].isna() != raw["receiver"].isna()).any():
        raise ValueError("Unresolved interactions must have both sender and receiver missing.")
    resolved = raw["receiver"].notna()
    direction_valid = (
        ((raw["sender"] == raw["cell_type_a"]) & (raw["receiver"] == raw["cell_type_b"]))
        | ((raw["sender"] == raw["cell_type_b"]) & (raw["receiver"] == raw["cell_type_a"]))
    )
    if (resolved & ~direction_valid.fillna(False)).any():
        raise ValueError("Resolved sender and receiver must match the original partner cell types.")
    if "direction_status" in raw:
        direction = raw["direction_status"]
        if not direction.isin(["a_to_b", "b_to_a", "unresolved"]).all():
            raise ValueError("interactions.direction_status contains an unsupported value.")
        if ((direction == "unresolved") != ~resolved).any():
            raise ValueError("Direction status conflicts with resolved sender/receiver identities.")
        forward = direction == "a_to_b"
        reverse = direction == "b_to_a"
        wrong = (
            (forward & ((raw["sender"] != raw["cell_type_a"]) | (raw["receiver"] != raw["cell_type_b"])))
            | (reverse & ((raw["sender"] != raw["cell_type_b"]) | (raw["receiver"] != raw["cell_type_a"])))
        )
        if wrong.fillna(False).any():
            raise ValueError("Direction status conflicts with original A/B partner identities.")
        if "directionality" in raw:
            explicit = raw["directionality"].notna() & raw["directionality"].ne("")
            forward_annotation = raw["directionality"].eq("Ligand-Receptor")
            if ((explicit & forward_annotation & direction.ne("a_to_b"))
                    | (explicit & ~forward_annotation & direction.ne("unresolved"))).any():
                raise ValueError("Direction status conflicts with explicit database directionality.")
        for role, partner, a, b in (("sender_partner", "ligand_partner", "partner_a", "partner_b"),
                                    ("receiver_partner", "receptor_partner", "partner_b", "partner_a")):
            if a not in raw or b not in raw:
                continue
            expected = raw[a].where(direction.eq("a_to_b"), raw[b]).where(resolved)
            for column in (role, partner):
                if column in raw and not raw[column].fillna("").eq(expected.fillna("")).all():
                    raise ValueError(f"{column} conflicts with molecular direction and original partners.")

    sample_identity = roster[_SAMPLE].drop_duplicates()
    _unique(sample_identity, ["source_id", "sample_id"], "sample_contrasts condition mapping")
    for identity in ("donor_id", "subject_id", "pair_id"):
        if identity in roster:
            _text(roster, [identity], "sample_contrasts", (identity,))
            _unique(roster[["source_id", "sample_id", identity]].drop_duplicates(),
                    ["source_id", "sample_id"], f"sample_contrasts {identity} mapping")
    contrast_definition = roster[_CONTRAST + ["group0", "group1"]].drop_duplicates()
    _unique(contrast_definition, _CONTRAST, "sample_contrasts group definitions")
    if (roster["group0"] == roster["group1"]).any():
        raise ValueError("A contrast requires distinct group0 and group1 labels.")
    if not ((roster["condition"] == roster["group0"]) | (roster["condition"] == roster["group1"])).all():
        raise ValueError("sample_contrasts contains a condition outside its declared contrast.")
    _known(raw, _SAMPLE, sample_identity, "interactions", "sample_contrasts")
    _known(activity, _SAMPLE, sample_identity, "programs", "sample_contrasts")
    # Biological identity is independent of sender/receiver direction. A known
    # identity cannot migrate to another aliquot during a sample-level join.
    for name, frame in (("interactions", raw), ("programs", activity)):
        for identity in ("donor_id", "pool_id"):
            if identity in frame and identity in roster:
                known = frame.loc[frame[identity].notna()]
                _known(known, _SAMPLE + [identity], roster, name + " " + identity, "sample_contrasts")
    _known(effects, _CONTRAST, contrast_definition, "state_effects", "sample_contrasts")
    _known(priors, _CONTRAST, contrast_definition, "links", "sample_contrasts")
    supplied_groups = {"group0", "group1"} & set(effects.columns)
    if supplied_groups:
        if supplied_groups != {"group0", "group1"}:
            raise ValueError("state_effects must supply both group0 and group1 or neither.")
        _text(effects, ["group0", "group1"], "state_effects")
        _known(effects, _CONTRAST + ["group0", "group1"], contrast_definition,
               "state_effects group definitions", "sample_contrasts")

    reserved = {"link_status", "program_join_status", "geometry_join_status", "_interaction_row"}
    if reserved & set(raw.columns):
        raise ValueError(f"interactions contains reserved output columns: {sorted(reserved & set(raw.columns))}.")
    raw["_interaction_row"] = range(len(raw))
    roster = roster.rename(columns={c: f"sample_{c}" for c in roster.columns if c not in roster_keys})
    _no_overlap(raw, roster, _SAMPLE, "sample_contrasts")
    out = raw.merge(roster, how="left", on=_SAMPLE, sort=False, validate="many_to_many")
    _consistent_metadata(out, _CONTRAST, ["method", "method_version", "normalization"],
                         "interactions contrast context")

    expected_expansion = raw[_SAMPLE].merge(roster[_SAMPLE], on=_SAMPLE, how="left").shape[0]
    if len(out) != expected_expansion:
        raise RuntimeError("Unexpected contrast-membership row expansion.")
    priors = priors.rename(columns={c: f"link_{c}" for c in priors.columns
                                   if c not in link_keys and not c.startswith("link_")})
    if not priors.columns.is_unique:
        raise ValueError("links contains column names that collide after the link_ prefix.")
    _no_overlap(out, priors, _LINK, "links")
    out = out.merge(priors, how="left", on=_LINK, sort=False, validate="many_to_many", indicator="_link_merge")
    out["link_status"] = out.pop("_link_merge").map({"left_only": "no_explicit_link", "both": "linked"}).astype(object)
    out.loc[out["receiver"].isna(), "link_status"] = "direction_unresolved"

    activity = activity.rename(columns={
        **{c: f"program_{c}" for c in activity.columns if c not in program_keys},
        "state": "receiver",
    })
    activity_join = _SAMPLE + ["receiver", "program"]
    _no_overlap(out, activity, activity_join, "programs")
    out = out.merge(activity, how="left", on=activity_join, sort=False, validate="many_to_one", indicator="_program_merge")
    out["program_join_status"] = out.pop("_program_merge").map({"left_only": "program_unavailable", "both": "joined"}).astype(object)
    out.loc[out["link_status"] != "linked", "program_join_status"] = "not_linked"

    effects = effects.rename(columns={
        **{c: f"geometry_{c}" for c in effects.columns if c not in effect_keys},
        "state": "receiver",
    })
    effect_join = _CONTRAST + ["receiver"]
    _no_overlap(out, effects, effect_join, "state_effects")
    out = out.merge(effects, how="left", on=effect_join, sort=False, validate="many_to_one", indicator="_geometry_merge")
    out["geometry_join_status"] = out.pop("_geometry_merge").map({"left_only": "geometry_unavailable", "both": "joined"}).astype(object)
    out.loc[out["receiver"].isna(), "geometry_join_status"] = "direction_unresolved"
    if set(out["_interaction_row"].tolist()) != set(raw["_interaction_row"].tolist()):
        raise RuntimeError("A supplied interaction row was lost during the evidence join.")
    out = out.sort_values("_interaction_row", kind="stable").drop(columns="_interaction_row").reset_index(drop=True)

    missing_samples = sample_identity.merge(raw[_SAMPLE].drop_duplicates(), how="left", on=_SAMPLE, indicator=True)
    missing_samples = missing_samples.loc[missing_samples["_merge"] == "left_only", _SAMPLE]
    out.attrs["schema_version"] = 1
    out.attrs["audit"] = {
        "interaction_rows": int(len(interactions)),
        "contrast_membership_rows": int(expected_expansion),
        "output_rows": int(len(out)),
        "explicit_link_rows": int(len(links)),
        "samples_without_interactions": missing_samples.to_dict(orient="records"),
        "identity_keys": list(_INTERACTION),
        "expansion": "declared sample contrasts and explicit program links only",
    }
    out.attrs["input_provenance"] = {
        name: deepcopy(frame.attrs) for name, frame in (
            ("interactions", interactions), ("sample_contrasts", sample_contrasts),
            ("state_effects", state_effects), ("programs", programs), ("links", links),
        )
    }
    out.attrs["inference"] = (
        "Identity join only. CPDB p-values retain cell-label-specificity semantics; "
        "no donor-level test, combined evidence score, signaling activity, or causality is inferred. "
        "Missing measurements are not zero. Shared RNA and regulatory priors are not independent validation."
    )
    return out

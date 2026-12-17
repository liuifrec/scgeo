# Analysis layers

[Overview](OVERVIEW.md) · [Quick start](QUICKSTART.md) · [Interpret results](RESULT_INTERPRETATION.md) · [Workflows](COMPANION_NOTEBOOKS.md)

## Robust shift

`scgeo.tl.robust_shift` estimates a state-level displacement in a chosen
representation. With `sample_key`, biological-sample centers are the relevant
units for sample-aware comparison. Report both the raw and normalized
displacement, the direction, the estimator, coverage, and the normalization
scale.

## Biological-sample uncertainty

When independent samples exist, resampling should occur at the biological
sample level. Cell resampling can describe computational stability but cannot
replace biological replication. Small sample counts limit interval precision
and exact-permutation resolution; they do not justify relabeling cells as
replicates.

## Representation stability

`scgeo.tl.representation_stability` compares prespecified representations. Mark
which representations form the primary consensus and which are sensitivity
views. Nested PCA dimensions share a basis and are not independent evidence.
Do not interpret high biological-condition mixing as automatically desirable.

## Local geometry

`scgeo.tl.local_geometry_stability` reports neighborhood overlap, neighbor
Jaccard, and local-shape distortion across representations and neighborhood
sizes. These diagnostics reveal representation sensitivity; they do not prove
universal biological preservation.

## Dynamics agreement

`scgeo.tl.velocity_shift_alignment` compares displacement with supplied
dynamics coordinates when those coordinates are available and scientifically
justified. Alignment and discordance are conditional on both representations.
Unavailable or inconsistent dynamics should remain visible rather than being
forced into a directional conclusion.

## Abundance and distribution

`scgeo.tl.mixscore` and `scgeo.tl.distribution_test` quantify related but
distinct structure. State proportions describe abundance. Energy distance,
MMD, sliced Wasserstein, or other distributional statistics describe shape or
separability at their stated comparison unit. Pooled-cell distances are
descriptive unless the design supplies a valid biological-sample analysis.

See [Result interpretation](RESULT_INTERPRETATION.md) for recommended reporting
language.

<a name="molecular-explanation-development"></a>

## Molecular explanation

`scgeo.tl.explain_shift` accounts for a stored displacement using a verified
affine expression map and the numerical mean/geometric-median center weights.
The signed gene contributions reconstruct the measured displacement to the
reported numerical tolerance. Program sums, local contrasts, sample proportions,
and optional supplied signed-regulon responses remain distinct evidence tables.
Sample-bootstrap stability conditions on the observed representation and axis;
it does not resolve self-inclusion or establish causal regulators. The status
`ok` means a nonzero contrast meets the requested coverage, not that its biology
is independently validated. Attached representation labels are copied from the
explicitly supplied compatible result, not recomputed. See [the workflow](EXPLAIN_SHIFT.md).

## Regulatory and communication evidence

**Development source required.** [Install a pinned revision](INSTALLATION.md#development-installation) to use `get.cellphonedb_results` and `get.communication_evidence`. A donor identifies a biological replicate. A sender or receiver identifies a cell population. A ligand or receptor identifies a molecular partner. Keep all three levels explicit when joining interactions to receiver programs and state effects.

The [communication guide](COMMUNICATION.md) covers complex subunits, missing data and sample coverage. Shared RNA measurements or annotations can produce agreement between analyses without independent validation.

"""Snakemake rules for pipeline plots and metrics.

Rules:
  fetch_gwtc3_injections     copy the GWTC-3 injection set into the run dir
  refresh_scitoken           refresh the DQSegDB SciToken before fetch_veto_segments
  fetch_veto_segments        query veto segments for the analyzed span
  compute_sensitive_volume   a population's sensitive volume vs. FAR, and its plot
  sensitive_volume           every active population's sensitive volume
  compute_sensitive_volume_at_far    a populations's sensitive volume at fixed far for mass combos
  sensitive_volume_at_far    every active population's sensitive volume at fixed far

The fetch rules are localrules, so compute_sensitive_volume reads only declared
inputs and needs no network access.
"""

import json

plots_dir = run_dir / "plots"
plots_log_dir = log_dir / "plots"

PLOTS_CONTAINER = container("plots")

VETOS = config["vetos"]

# Populations with mass combos for a sensitive volume at a single FAR
SV_FAR_POPULATIONS = [p for p in POPULATIONS if population_cfg(p, "sv_far_mass_combos")]


localrules:
    fetch_gwtc3_injections,
    refresh_scitoken,
    fetch_veto_segments,


rule fetch_gwtc3_injections:
    """Copy the GWTC-3 sensitivity injection set from Zenodo (via cache)."""
    output:
        str(plots_dir / "gwtc3_injections.hdf5"),
    log:
        str(plots_log_dir / "fetch_gwtc3_injections.log"),
    container:
        PLOTS_CONTAINER
    script:
        "scripts/fetch_gwtc3_injections.py"


rule refresh_scitoken:
    """Refresh the DQSegDB SciToken on the submit node prior to fetching vetos.

The token from start-up might have expired by the time we get to plotting,
so refresh it here before we run `fetch_veto_segments`.
"""
    input:
        background=str(infer_dir / "background.hdf5"),
    output:
        temp(touch(str(plots_dir / "scitoken_refreshed"))),
    run:
        authenticate()


rule fetch_veto_segments:
    """Query DQSegDB for the veto segments covering the background."""
    input:
        background=str(infer_dir / "background.hdf5"),
        scitoken=rules.refresh_scitoken.output[0],
    output:
        str(plots_dir / "veto_segments.json"),
    log:
        str(plots_log_dir / "fetch_veto_segments.log"),
    container:
        PLOTS_CONTAINER
    params:
        vetos=VETOS,
        ifos=config["ifos"],
        segment_server=config["segment_server"],
    script:
        "scripts/fetch_veto_segments.py"


rule compute_sensitive_volume:
    """Compute a population's sensitive volume vs. FAR, against the
background shared by every population, and plot it against LVK pipelines.
"""
    input:
        **({"veto_segments": str(plots_dir / "veto_segments.json")} if VETOS else {}),
        background=str(infer_dir / "background.hdf5"),
        foreground=str(infer_dir / "foreground_{population}.hdf5"),
        rejected_params=str(
            test_waveforms / "{population}" / "rejected_parameters.hdf5"
        ),
        injection_file=str(plots_dir / "gwtc3_injections.hdf5"),
    output:
        sv_data=str(plots_dir / "{population}" / "sensitive_volume.hdf5"),
        sv_plot=str(plots_dir / "{population}" / "sensitive_volume.html"),
        gwtc3_sv=str(plots_dir / "{population}" / "gwtc-3_pipeline_sv.hdf5"),
    log:
        str(plots_log_dir / "sensitive_volume-{population}.log"),
    container:
        PLOTS_CONTAINER
    resources:
        **rule_resources("sensitive_volume", "plots"),
    params:
        ifos=_fmt_list(config["ifos"]),
        mass_combos=lambda wc: json.dumps(population_cfg(wc.population, "mass_combos")),
        source_prior=lambda wc: population_cfg(wc.population, "prior"),
        vetos=_fmt_list(VETOS or []),
    shell:
        "sensitive-volume"
        " --background {input.background}"
        " --foreground {input.foreground}"
        " --rejected_params {input.rejected_params}"
        " --injection_file {input.injection_file}"
        " --ifos '{params.ifos}'"
        " --mass_combos '{params.mass_combos}'"
        " --source_prior {params.source_prior}"
        " --output_file {output.sv_data}"
        " --plot_file {output.sv_plot}"
        " --gwtc3_file {output.gwtc3_sv}"
        # Omitted entirely when unset. If we pass an empty list,
        # we still do a query.
        + (
            " --vetos '{params.vetos}' --veto_segments {input.veto_segments}"
            if VETOS
            else ""
        )
        + " &> {log}"


rule compute_sensitive_volume_at_far:
    """Compute a population's sensitive volume at one FAR, sv_far, for each
of its sv_far_mass_combos, and plot it as a bubble per mass combo.
"""
    input:
        **({"veto_segments": str(plots_dir / "veto_segments.json")} if VETOS else {}),
        background=str(infer_dir / "background.hdf5"),
        foreground=str(infer_dir / "foreground_{population}.hdf5"),
        rejected_params=str(
            test_waveforms / "{population}" / "rejected_parameters.hdf5"
        ),
    output:
        sv_data=str(plots_dir / "{population}" / "sensitive_volume_at_far.hdf5"),
        sv_plot=str(plots_dir / "{population}" / "sensitive_volume_at_far.html"),
    log:
        str(plots_log_dir / "sensitive_volume_at_far-{population}.log"),
    container:
        PLOTS_CONTAINER
    resources:
        **rule_resources("sensitive_volume", "plots"),
    params:
        ifos=_fmt_list(config["ifos"]),
        mass_combos=lambda wc: json.dumps(
            population_cfg(wc.population, "sv_far_mass_combos")
        ),
        far=lambda wc: population_cfg(wc.population, "sv_far"),
        source_prior=lambda wc: population_cfg(wc.population, "prior"),
        vetos=_fmt_list(VETOS or []),
    shell:
        "sensitive-volume-at-far"
        " --background {input.background}"
        " --foreground {input.foreground}"
        " --rejected_params {input.rejected_params}"
        " --ifos '{params.ifos}'"
        " --mass_combos '{params.mass_combos}'"
        " --source_prior {params.source_prior}"
        " --far {params.far}"
        " --output_file {output.sv_data}"
        " --plot_file {output.sv_plot}"
        + (
            " --vetos '{params.vetos}' --veto_segments {input.veto_segments}"
            if VETOS
            else ""
        )
        + " &> {log}"


rule sensitive_volume:
    """Target rule: every active population's sensitive volume.

Runs no command. compute_sensitive_volume has a {population} wildcard,
so it can't be run by name; this asks for all of its outputs instead.
R&P runs have none, since they have no testing injections.
"""
    input:
        (
            expand(rules.compute_sensitive_volume.output, population=POPULATIONS)
            if ANALYSIS_TYPE == "hdf5"
            else []
        ),
    localrule: True


rule sensitive_volume_at_far:
    """Target rule: the sensitive volume at sv_far of every active
population that sets sv_far_mass_combos, as bubble plots.

Runs no command; like sensitive_volume, it asks for all of
compute_sensitive_volume_at_far's outputs.
"""
    input:
        (
            expand(
                rules.compute_sensitive_volume_at_far.output,
                population=SV_FAR_POPULATIONS,
            )
            if ANALYSIS_TYPE == "hdf5"
            else []
        ),
    localrule: True

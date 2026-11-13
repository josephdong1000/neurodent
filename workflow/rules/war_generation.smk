"""
WAR Generation Rules
===================

Rules for generating Windowed Analysis Results (WARs) from raw EEG data.
This corresponds to the pipeline-war-* scripts in the original workflow.
"""


rule war_generation:
    """
    Generate WAR (Windowed Analysis Results) with integrated spike detection for a specific animal.

    This rule:
    1. Generates WAR with all frequency-domain features
    2. Runs frequency-domain spike detection (FDSAR)
    3. Integrates spike features (nspike, lognspike) into WAR
    4. Saves both WAR and FDSAR results

    Its config param leaves out the filter settings (pre_filter_config), so choosing the
    autoreject configuration or changing a filter threshold reruns no WAR.
    """
    output:
        war_parquet="results/wars/{animal}/war.parquet",
        war_json="results/wars/{animal}/war.json",
        fdsar_dir=directory("results/fdsars/{animal}"),
    params:
        animal_folders=get_animal_folders,
        animal_id=get_animal_id,
        is_split_recording=lambda wc: get_joint_session_channels(wc) is not None,
        channel_subset=get_joint_session_channels,  # None for regular animals, list for joint sessions
        config=pre_filter_config(config),
        samples_config=samples_config,
    threads: config["cluster"]["war_generation"]["threads"]
    retries:
        config["cluster"]["war_generation"]["retries"]
    resources:
        **rule_resources(config["cluster"]["war_generation"]),
    log:
        stdout="logs/war_generation/{animal}.out",
        stderr="logs/war_generation/{animal}.err",
    script:
        "../scripts/generate_wars.py"

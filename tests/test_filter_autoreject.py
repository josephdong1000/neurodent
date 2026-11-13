"""Masking the cells an autoreject configuration flags, eagerly and streamed, and in the pipeline scripts.

``filter_autoreject`` masks each flagged (window, channel) cell as the fragment filters mask cells, from
the WAR's autoreject column; ``apply_filters`` takes it as the "autoreject" entry. Eager and streaming
results are identical. The manual channel filter applies the configuration of
``analysis.autoreject_filter`` before the dataset config's bad_channels lists, and leaves the lists out
in replace mode; war_fragment_filtering and the LOF branch never apply it, so the branches give the
combinations the evaluation scores.
"""

import copy
import importlib.util
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from neurodent import constants
from neurodent.results import WindowAnalysisResult
from neurodent.results.autoreject_column import flag_cells, flag_mask
from neurodent.results.feature_utils import extract_linear_array
from neurodent.workflow.utils import check_autoreject_config

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "workflow" / "scripts"
COLUMN = constants.AUTOREJECT_COLUMN
CONFIGS = ["autoreject/self", "welch/v2/self+CMR@nf20_na50", "welch/v3/self@nf80_na200"]
CHOSEN = CONFIGS[1]
ANIMALS = [
    ("a1", "A1", "WT", "Male", {"days": 2, "channels": ["LMot", "RMot", "LBar", "RBar"]}),
    ("a2", "A2", "KO", "Female", {"windows": 30, "channels": ["LMot", "RMot", "LBar", "RBar", "LAud"]}),
]


def _flags(n_windows, n_channels, seed):
    """Random flags; window 4 is flagged on every channel but one, and row 3 holds None."""
    flags = np.random.default_rng(seed).random((n_windows, len(CONFIGS), n_channels)) < 0.25
    flags[4, 1, :-1] = True
    flags[4, 1, -1] = False
    cells = flag_cells(flags, CONFIGS)
    cells[3] = None
    return cells


@pytest.fixture
def wars(create_war_files, tmp_path):
    """Folders of WARs with the autoreject column, and of the same WARs without it.

    The WARs with the column also hold LOF scores that flag RMot in every recording.
    """
    out = []
    for seed, (parquet_path, _) in enumerate(create_war_files(ANIMALS)):
        war = WindowAnalysisResult.load_parquet_and_json(parquet_path.parent)
        war.result[COLUMN] = _flags(len(war.result), len(war.channel_names), seed)
        channels = list(war.channel_names)
        war.lof_scores_dict = {
            day: {"lof_scores": [3.0 if ch == "RMot" else 1.0 for ch in channels], "channel_names": channels}
            for day in war.result["animalday"].unique()
        }
        folder = tmp_path / "flagged" / parquet_path.parent.name
        war.save_parquet_and_json(folder)
        out.append((folder, parquet_path.parent))
    return out


def _load(folder):
    return WindowAnalysisResult.load_parquet_and_json(folder, filename="war")


def _stream(folder, out, chain):
    lazy = WindowAnalysisResult.scan_parquet_and_json(folder)
    chain(lazy)
    lazy.save_parquet_and_json(out, batch_size=7)
    return _load(out)


def _assert_same_result(a, b):
    pd.testing.assert_frame_equal(a.result.reset_index(drop=True), b.result.reset_index(drop=True))


def test_flagged_cells_are_masked_and_nothing_else(wars):
    for folder, _ in wars:
        war = _load(folder)
        flags = flag_mask(war.result[COLUMN], CHOSEN, len(war.channel_names))
        assert not flags[3].any(), "a row without flags is kept"

        filtered = war.filter_autoreject(CHOSEN)

        before = np.isnan(extract_linear_array(war.result["rms"]))
        after = np.isnan(extract_linear_array(filtered.result["rms"]))
        assert np.array_equal(after, before | flags)
        _assert_same_result(filtered, war._create_filtered_copy(~flags))
        assert filtered.result[COLUMN].tolist() == war.result[COLUMN].tolist(), "the column is kept"


def test_eager_and_streaming_results_are_identical(wars, tmp_path):
    for folder, _ in wars:
        eager = _load(folder).filter_autoreject(CHOSEN)
        through_config = _load(folder).apply_filters({"autoreject": {"configuration": CHOSEN}}, min_valid_channels=0)
        streamed = _stream(folder, tmp_path / "s1" / folder.name, lambda w: w.filter_autoreject(CHOSEN))
        streamed_config = _stream(
            folder, tmp_path / "s2" / folder.name,
            lambda w: w.apply_filters({"autoreject": {"configuration": CHOSEN}}, min_valid_channels=0),
        )
        for other in (through_config, streamed, streamed_config):
            _assert_same_result(eager, other)


def test_with_a_minimum_of_valid_channels_eager_and_streaming_agree(wars, tmp_path):
    folder, _ = wars[0]
    config = {"high_rms": {"max_rms": 1.3}, "autoreject": {"configuration": CHOSEN}}
    eager = _load(folder).apply_filters(config, min_valid_channels=3)
    streamed = _stream(folder, tmp_path / "s", lambda w: w.apply_filters(config, min_valid_channels=3))
    _assert_same_result(eager, streamed)
    rms = np.isnan(extract_linear_array(eager.result["rms"]))
    assert rms[4].all(), "window 4 keeps one channel, under the minimum, so it goes whole"


def test_fragment_filters_then_autoreject_is_f_or_a(wars, tmp_path):
    """The pipeline order: the fragment filters with their window rule, then the flags with none."""
    folder, _ = wars[1]
    fragment = {"high_rms": {"max_rms": 1.3}, "low_rms": {"min_rms": 0.7}}
    war = _load(folder)
    f_only = war.apply_filters(fragment, min_valid_channels=3)
    combined = f_only.filter_autoreject(CHOSEN)
    streamed = _stream(
        folder, tmp_path / "s",
        lambda w: w.apply_filters(fragment, min_valid_channels=3).filter_autoreject(CHOSEN),
    )
    _assert_same_result(combined, streamed)
    f_rejects = np.isnan(extract_linear_array(f_only.result["rms"]))
    a_rejects = flag_mask(war.result[COLUMN], CHOSEN, len(war.channel_names))
    assert np.array_equal(np.isnan(extract_linear_array(combined.result["rms"])), f_rejects | a_rejects)


def test_a_streamed_chain_of_filters_equals_the_eager_chain(wars, tmp_path):
    """The second filter's z-scores are taken over what the first left, in both engines.

    The streaming engine used to raise TypeError on a second apply_filters in one chain.
    """
    _, plain = wars[1]
    first, second = {"high_rms": {"max_rms": 1.2}}, {"logrms_range": {"z_range": 1}}
    eager = _load(plain).apply_filters(first, min_valid_channels=2).apply_filters(second, min_valid_channels=2)
    streamed = _stream(
        plain, tmp_path / "s",
        lambda w: w.apply_filters(first, min_valid_channels=2).apply_filters(second, min_valid_channels=2),
    )
    _assert_same_result(eager, streamed)
    one_pass = _load(plain).apply_filters({**first, **second}, min_valid_channels=2)
    assert not np.array_equal(
        np.isnan(extract_linear_array(eager.result["rms"])), np.isnan(extract_linear_array(one_pass.result["rms"]))
    ), "chaining differs from one call, so the comparison above shows the chain's order is kept"


def test_a_war_without_the_column_is_refused_naming_it(wars):
    _, plain = wars[0]
    war = _load(plain)
    with pytest.raises(ValueError, match="'autoreject' column, which this WAR does not have"):
        war.filter_autoreject(CHOSEN)
    with pytest.raises(ValueError, match="'autoreject' column, which this WAR does not have"):
        war.apply_filters({"autoreject": {"configuration": CHOSEN}})
    lazy = WindowAnalysisResult.scan_parquet_and_json(plain)
    with pytest.raises(ValueError, match="'autoreject' column, which .*war.parquet does not have"):
        lazy.filter_autoreject(CHOSEN)
    with pytest.raises(ValueError, match="'autoreject' column"):
        lazy.apply_filters({"autoreject": {"configuration": CHOSEN}})


def test_a_configuration_the_column_lacks_or_none_is_refused(wars, tmp_path):
    folder, _ = wars[0]
    with pytest.raises(ValueError, match="holds no configuration 'welch/v2/self@nf40_na100'"):
        _load(folder).filter_autoreject("welch/v2/self@nf40_na100")
    with pytest.raises(ValueError, match="holds no configuration"):
        _stream(folder, tmp_path / "s", lambda w: w.filter_autoreject("welch/v2/self@nf40_na100"))
    with pytest.raises(ValueError, match="needs a configuration"):
        _load(folder).apply_filters({"autoreject": {"configuration": None}})
    with pytest.raises(ValueError, match="needs a configuration"):
        WindowAnalysisResult.scan_parquet_and_json(folder).apply_filters({"autoreject": {}})


# The pipeline scripts and config


def _run_script(name, src, dst, config, samples_config, **params):
    """Run ``workflow/scripts/<name>.py`` on the WAR in ``src``, writing ``dst``, with a stand-in snakemake object."""
    spec = importlib.util.spec_from_file_location(f"autoreject_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # main() is guarded by __name__, so nothing runs
    module.setup_snakemake_logging = lambda _: logging.getLogger(f"autoreject_{name}")
    module.snakemake = SimpleNamespace(
        input=SimpleNamespace(war_parquet=str(src / "war.parquet"), war_json=str(src / "war.json")),
        output=SimpleNamespace(war_parquet=str(dst / "war.parquet")),
        params=SimpleNamespace(config=config, samples_config=samples_config, animal_folder="folder",
                               animal_id="A1", **params),
        wildcards=SimpleNamespace(animal="a1"))
    module.main()
    return _load(dst)


FRAGMENT = {"logrms_range": {"z_range": 3}, "high_rms": {"max_rms": 1.4}, "low_rms": {"min_rms": 0.6},
            "high_beta": {"max_beta_prop": 2.0}}
MANUAL = {"reject_channels": [], "min_valid_channels": 3}
LOF = {"reject_lof_threshold": 2.5, "reject_channels": [], "min_valid_channels": 3}


def _config(configuration=None, mode=None):
    manual = dict(MANUAL) if mode is None else {**MANUAL, "autoreject_mode": mode}
    analysis = {"fragment_filter_config": copy.deepcopy(FRAGMENT),
                "channel_filter_config": {"manual": manual, "lof": dict(LOF)}}
    if configuration is not None:
        analysis["autoreject_filter"] = {"configuration": configuration}
    return {"analysis": analysis}


def _rejected(war):
    """The (W, C) cells a WAR holds no rms for."""
    return np.isnan(extract_linear_array(war.result["rms"]))


def _list_rejects(war, bad_channels_dict):
    """The cells the manual or LOF lists reject on ``war``, with the branch's minimum of valid channels."""
    return _rejected(war.apply_filters(
        {"reject_channels": {"bad_channels": []}, "reject_channels_by_session": {"bad_channels_dict": bad_channels_dict}},
        min_valid_channels=3,
    ))


def test_fragment_script_never_applies_the_autoreject_configuration(wars, tmp_path):
    """The fragment-filtered WAR is F whether or not a configuration is chosen.

    war_fragment_filtering used to mask the configuration after the fragment filters, which put it
    into both channel-filter branches.
    """
    folder, plain = wars[0]
    expected = _load(folder).apply_filters(FRAGMENT, min_valid_channels=3)
    for name, config in (("off", _config()), ("on", _config(CHOSEN)),
                         ("null", {"analysis": {**_config()["analysis"], "autoreject_filter": {"configuration": None}}})):
        _assert_same_result(_run_script("filter_wars_fragments", folder, tmp_path / name, config, {}), expected)
    off_plain = _run_script("filter_wars_fragments", plain, tmp_path / "off_plain", _config(), {})
    pd.testing.assert_frame_equal(
        expected.result.drop(columns=[COLUMN]).reset_index(drop=True), off_plain.result.reset_index(drop=True),
        obj="the column changes no feature",
    )


def test_manual_branch_adds_the_configuration_to_the_lists_or_replaces_them(wars, tmp_path):
    folder, _ = wars[0]
    war = _load(folder)
    animaldays = list(war.result["animalday"].unique())
    samples = {"bad_channels": {"A1": {animaldays[0]: ["LMot"], animaldays[1]: [], "_all": ["RBar"]}}}
    runs = {}
    for name, config in (("off", _config()), ("default", _config(CHOSEN)), ("add", _config(CHOSEN, "add")),
                         ("replace", _config(CHOSEN, "replace"))):
        runs[name] = _run_script("filter_wars_channels", folder, tmp_path / name, config,
                                 copy.deepcopy(samples), filter_type="manual")
    _assert_same_result(runs["default"], runs["add"])
    lists = _list_rejects(war, {animaldays[0]: ["LMot", "RBar"], animaldays[1]: ["RBar"]})
    flags = flag_mask(war.result[COLUMN], CHOSEN, len(war.channel_names))
    assert flags.any() and (flags & ~lists).any()
    np.testing.assert_array_equal(_rejected(runs["off"]), lists, err_msg="no configuration: the lists as before")
    np.testing.assert_array_equal(_rejected(runs["add"]), lists | flags)
    np.testing.assert_array_equal(
        _rejected(runs["replace"]), _rejected(war) | flags, err_msg="replace mode rejects no listed channel"
    )
    with pytest.raises(ValueError, match="needs|nothing would take their place"):
        _run_script("filter_wars_channels", folder, tmp_path / "bad", _config(None, "replace"),
                    copy.deepcopy(samples), filter_type="manual")


@pytest.mark.parametrize("which", [0, 1])
def test_the_branches_give_the_combinations_the_evaluation_scores(wars, tmp_path, which):
    """Through the fragment script: add gives F or M or A, replace F or A, and LOF F or L, configuration or not.

    The LOF branch used to give F or A or L, since the fragment script masked the configuration.
    """
    folder, _ = wars[which]
    war = _load(folder)
    animaldays = list(war.result["animalday"].unique())
    entry = {day: ["LBar"] for day in animaldays}
    samples = {"bad_channels": {"A1": entry}}
    frag = tmp_path / "frag"
    f = _rejected(_run_script("filter_wars_fragments", folder, frag, _config(CHOSEN), {}))
    m = _list_rejects(war, entry)
    a = flag_mask(war.result[COLUMN], CHOSEN, len(war.channel_names))
    lof = _list_rejects(war, war.get_bad_channels_by_lof_threshold(LOF["reject_lof_threshold"]))
    assert lof.all(axis=0)[war.channel_names.index("RMot")]
    expected = {("add", CHOSEN): f | m | a, ("replace", CHOSEN): f | a, ("add", None): f | m,
                ("lof", CHOSEN): f | lof, ("lof", None): f | lof}
    for (mode, configuration), want in expected.items():
        filter_type = "lof" if mode == "lof" else "manual"
        config = _config(configuration, None if mode == "lof" else mode)
        got = _run_script("filter_wars_channels", frag, tmp_path / f"{mode}_{configuration is not None}", config,
                          copy.deepcopy(samples), filter_type=filter_type)
        np.testing.assert_array_equal(_rejected(got), want, err_msg=f"{mode} {configuration}")
    assert (a & ~(f | lof)).any(), "the configuration flags cells the LOF branch keeps"


@pytest.mark.parametrize("analysis, match", [
    ({"autoreject_filter": {"configuration": "v2/self"}}, "not an autoreject configuration"),
    ({"channel_filter_config": {"manual": {"autoreject_mode": "replace"}}}, "needs analysis.autoreject_filter"),
])
def test_the_snakefile_check_refuses_settings_the_scripts_would_refuse(analysis, match):
    with pytest.raises(ValueError, match=match):
        check_autoreject_config({"analysis": analysis})


@pytest.mark.parametrize("path, value", [
    (("analysis", "autoreject_filters"), {"configuration": CHOSEN}),
    (("analysis", "Auto_Reject_Filter"), {"configuration": CHOSEN}),
    (("analysis", "channel_filter_config", "manual", "autoreject_mod"), "replace"),
    (("analysis", "channel_filter_config", "lof", "autoreject_mode"), "add"),
    (("analysis", "war_generation", "compute_windowed_analysis", "autorejects"), {"configurations": "all"}),
    (("analysis", "war_generation", "autoreject"), {"configurations": "all"}),
    (("analysis", "fragment_filter_config", "autoreject"), {"configuration": CHOSEN}),
    (("autoreject_filter",), {"configuration": CHOSEN}),
])
def test_the_snakefile_check_refuses_a_key_naming_autoreject_that_is_no_setting(path, value):
    """A misspelled or misplaced setting used to pass the schema and the check, and the run ignored it."""
    import yaml

    config = yaml.safe_load((REPO / "config" / "config.yaml").read_text())
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=re.escape(f"['{'.'.join(path)}'] name autoreject")):
        check_autoreject_config(config)


@pytest.mark.parametrize("dataset", sorted(p.stem for p in (REPO / "config" / "datasets").glob("*.yaml")))
def test_the_snakefile_check_accepts_every_shipped_dataset(dataset, tmp_path):
    from neurodent.workflow.utils.config import load_dataset_config

    check_autoreject_config(load_dataset_config(
        dataset, config_path=REPO / "config" / "config.yaml", local_path=tmp_path / "none.yaml",
        datasets_dir=REPO / "config" / "datasets",
    ))


def test_the_snakefile_check_accepts_the_shipped_settings_and_a_grid_name():
    import yaml

    shipped = yaml.safe_load((REPO / "config" / "config.yaml").read_text())
    check_autoreject_config(shipped)
    assert shipped["analysis"]["autoreject_filter"]["configuration"] is None
    assert shipped["analysis"]["channel_filter_config"]["manual"]["autoreject_mode"] == "add"
    replace = _generation({"configurations": "all"}, CHOSEN)
    replace["analysis"]["channel_filter_config"] = {"manual": {"autoreject_mode": "replace"}}
    check_autoreject_config(replace)


# WAR generation settings


def _generation(autoreject, configuration=None):
    analysis = {"war_generation": {"compute_windowed_analysis": {"autoreject": autoreject}}}
    if configuration is not None:
        analysis["autoreject_filter"] = {"configuration": configuration}
    return {"analysis": analysis}


@pytest.mark.parametrize("config, match", [
    (_generation({"configurations": ["autoreject/self", "v3/self"]}), r"names \['v3/self'\]"),
    (_generation(None, CHOSEN), "store no autoreject flags"),
    (_generation({"configurations": ["autoreject/self"]}, CHOSEN), "not among the configurations"),
])
def test_the_snakefile_check_refuses_flags_the_wars_will_not_store(config, match):
    with pytest.raises(ValueError, match=match):
        check_autoreject_config(config)


def test_the_shipped_config_stores_every_configuration_and_validates():
    import jsonschema
    import yaml

    from neurodent.results import autoreject_detector as adr
    from neurodent.workflow.utils.config import merge_dataset_config

    shipped = yaml.safe_load((REPO / "config" / "config.yaml").read_text())
    assert shipped["analysis"]["war_generation"]["compute_windowed_analysis"]["autoreject"] == {
        "configurations": "all", "max_fit_fragments": adr.MAX_FIT_FRAGMENTS, "fit_seed": 0,
    }
    for name in ("autoreject/self", CHOSEN, adr.grid_config_names()[-1]):
        chosen = copy.deepcopy(shipped)
        chosen["analysis"]["autoreject_filter"]["configuration"] = name
        check_autoreject_config(chosen)
    schema = yaml.safe_load((REPO / "workflow" / "schemas" / "config.schema.yaml").read_text())
    merged, _ = merge_dataset_config(shipped, "example", datasets_dir=REPO / "config" / "datasets")
    jsonschema.Draft202012Validator(schema).validate(merged)
    for path, value in (
        (("war_generation", "compute_windowed_analysis", "autoreject", "fit_sed"), 0),
        (("war_generation", "compute_windowed_analysis", "autoreject", "configurations"), "every"),
        (("autoreject_filter", "config"), CHOSEN),
        (("channel_filter_config", "manual", "autoreject_mode"), "both"),
    ):
        bad = copy.deepcopy(merged)
        target = bad["analysis"]
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(schema).validate(bad)


def _generate_until_windowed_analysis(monkeypatch, config):
    """Run generate_war_for_animal on ``config`` until compute_windowed_analysis, and return what it was given.

    Returns:
        dict: ``lof``, the keyword arguments of compute_bad_channels, and ``cwa``, those of
        compute_windowed_analysis.
    """
    import contextlib

    spec = importlib.util.spec_from_file_location("generate_wars_autoreject", SCRIPTS / "generate_wars.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # main() is guarded by __name__, so nothing runs
    module.snakemake = SimpleNamespace(
        threads=1, resources=SimpleNamespace(mem_mb=8000),
        config={"temp_directory": "/unused", "cluster": {"war_generation": {"interface": None}}},
    )
    monkeypatch.setattr(module.core.utils, "set_temp_directory", lambda *_: None)
    monkeypatch.setattr(module, "apply_samples_config", lambda *_: None)
    monkeypatch.setattr(module, "LocalCluster", lambda **_: contextlib.nullcontext(
        SimpleNamespace(dashboard_link="unused")))
    monkeypatch.setattr(module, "Client", lambda _: contextlib.nullcontext(
        SimpleNamespace(scheduler_info=lambda: {"workers": {}})))
    monkeypatch.setattr(module, "load_animal_recordings", lambda *a, **k: SimpleNamespace())
    received = {}

    class Analyzer:
        def __init__(self, ao):
            pass

        def compute_bad_channels(self, **kwargs):
            received["lof"] = kwargs

        def compute_windowed_analysis(self, features, **kwargs):
            received["cwa"] = kwargs
            raise RuntimeError("stop after recording the settings")

    monkeypatch.setattr(module, "AnimalAnalyzer", Analyzer)
    with pytest.raises(RuntimeError, match="stop after"):
        module.generate_war_for_animal(
            samples_config={}, config=config, animal_folders=[("", "A1", "")], animal_id="A1",
            channel_subset=None, logger=SimpleNamespace(info=lambda *_: None, error=lambda *_: None),
        )
    return received


@pytest.mark.parametrize("dataset", ["example", "iqsec2"])
def test_generate_wars_reads_nothing_its_params_leave_out(monkeypatch, tmp_path, dataset):
    """war_generation's params are pre_filter_config, without the filter settings, and the script still runs."""
    from neurodent.workflow.utils import pre_filter_config
    from neurodent.workflow.utils.config import load_dataset_config

    config = load_dataset_config(dataset, config_path=REPO / "config" / "config.yaml",
                                 local_path=tmp_path / "none.yaml", datasets_dir=REPO / "config" / "datasets")
    params = pre_filter_config(config)
    assert "autoreject_filter" not in params["analysis"] and "fragment_filter_config" not in params["analysis"]
    received = _generate_until_windowed_analysis(monkeypatch, params)
    cwa = config["analysis"]["war_generation"]["compute_windowed_analysis"]
    assert received["cwa"]["autoreject"] == cwa["autoreject"]
    assert received["lof"]["lof_chunk_duration_s"] == config["analysis"]["channel_filter_config"]["lof"][
        "lof_chunk_duration_s"]


def test_generate_wars_passes_the_autoreject_settings_on(monkeypatch):
    settings = {"configurations": [CHOSEN], "max_fit_fragments": 1000, "fit_seed": 2}
    config = {"analysis": {
        "channel_filter_config": {"lof": {}},
        "war_generation": {"compute_windowed_analysis": {"features": ["rms"], "autoreject": settings}},
    }}
    assert _generate_until_windowed_analysis(monkeypatch, config)["cwa"]["autoreject"] == settings


# From generation to the manual channel-filtered WAR


def test_generated_flags_mask_their_own_cells_after_standardization(tmp_path, monkeypatch):
    """Generate a WAR with flags, standardize it to another channel order, and filter it with the scripts.

    The fragment script leaves the flagged cells alone, and the manual channel filter masks them.
    """
    import datetime

    si = pytest.importorskip("spikeinterface.core")
    from neurodent.analysis import AnimalAnalyzer
    from neurodent.analysis.autoreject_flags import compute_autoreject_flags
    from neurodent.loading import AnimalOrganizer, LongRecordingOrganizer

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    channels, fs, window = ["LMot", "RMot", "LBar"], 1000, 5000
    rng = np.random.default_rng(4)
    data = rng.standard_normal((11 * window + 300, 3)) * 30
    for w, c in ((2, 0), (6, 2), (8, 1)):
        data[w * window + 1000:w * window + 1200, c] += 2500.0
    rec = si.NumpyRecording(data.astype(np.float32), sampling_frequency=float(fs)).rename_channels(
        new_channel_ids=channels)
    lro = LongRecordingOrganizer(item=None, recording=rec)
    lro.manual_datetimes = datetime.datetime(2024, 5, 1, 10)
    lro.datetimes_are_start = True
    lro.finalize_file_timestamps()
    ao = AnimalOrganizer.from_lros([lro], animal_id="A1", genotype="WT")
    settings = {"configurations": ["autoreject/self", CHOSEN]}
    war = AnimalAnalyzer(ao).compute_windowed_analysis(["rms"], window_s=5, autoreject=settings)
    war.save_parquet_and_json(tmp_path / "war")
    expected = compute_autoreject_flags(lro, settings["configurations"], window_s=5)

    target = ["LBar", "LAud", "LMot", "RMot"]
    config = {"analysis": {"standardization": {"channel_reorder": target, "use_abbrevs": True},
                           "fragment_filter_config": {"high_rms": {"max_rms": 1e9}},
                           "autoreject_filter": {"configuration": "autoreject/self"},
                           "channel_filter_config": {"manual": dict(MANUAL)}}}
    std = _run_script("standardize_wars", tmp_path / "war", tmp_path / "std", config, {})
    frag = _run_script("filter_wars_fragments", tmp_path / "std", tmp_path / "frag", config, {})
    manual = _run_script("filter_wars_channels", tmp_path / "frag", tmp_path / "manual", config, {},
                         filter_type="manual")

    assert std.channel_names == target
    assert _rejected(frag)[:, [j for j, ch in enumerate(target) if ch != "LAud"]].sum() == 0, \
        "the fragment script masks no flagged cell"
    rms = extract_linear_array(manual.result["rms"])
    for i in range(len(manual.result)):
        for j, ch in enumerate(target):
            flagged = ch in channels and expected.flags[i, 0, channels.index(ch)]
            assert np.isnan(rms[i, j]) == (flagged or ch == "LAud"), (i, ch)
    for w, c in ((2, 0), (6, 2), (8, 1)):
        assert np.isnan(rms[w, target.index(channels[c])]), "each burst's cell is masked"

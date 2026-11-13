"""Samples-config lifecycle and config-dict helpers for Snakemake workflows."""

import copy
import json
import re
from pathlib import Path


def load_samples_config(path: "str | Path") -> dict:
    """Load a samples config from a ``.yaml``/``.yml`` or ``.json`` file.

    The format is chosen from the file suffix, so samples configs can be
    migrated to YAML one dataset at a time while older ``.json`` configs keep
    working unchanged.

    Args:
        path: Path to the samples config file. Must end in ``.yaml``, ``.yml``,
            or ``.json``.

    Returns:
        dict: The parsed samples config.

    Raises:
        ValueError: If the file suffix is not a supported config format.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        import yaml

        with open(path, "r") as f:
            return yaml.safe_load(f)
    if suffix == ".json":
        with open(path, "r") as f:
            return json.load(f)
    raise ValueError(
        f"Unsupported samples config format: '{path.suffix}' ({path}). "
        "Expected .yaml, .yml, or .json."
    )


def resolve_samples_config(config: dict) -> dict:
    """Resolve the samples config from a merged pipeline ``config``.

    Supports two dataset shapes:

    - **Single-file** datasets carry the samples inventory inline under a
      top-level ``samples_data`` key (the dataset config and the samples
      inventory live in one file).
    - **Two-file** datasets carry a ``samples.samples_file`` path pointing at a
      separate ``.json``/``.yaml`` samples file (loaded via
      :func:`load_samples_config`).

    Args:
        config: The merged Snakemake pipeline config dict.

    Returns:
        dict: The (unexpanded) samples config.

    Raises:
        KeyError: If neither ``samples_data`` nor ``samples.samples_file`` is present.
    """
    if config.get("samples_data") is not None:
        return config["samples_data"]
    samples = config.get("samples", {})
    if samples.get("samples_file"):
        return load_samples_config(samples["samples_file"])
    raise KeyError(
        "Config needs a top-level 'samples_data' block (inline) or "
        "'samples.samples_file' (path)."
    )


def apply_samples_config(samples_config: dict):
    """Apply a samples config to the global ``neurodent.constants`` (pipeline front door).

    Installs the per-dataset globals from one samples config: the channel map
    (:data:`CHANNEL_MAP`, via :func:`~neurodent.set_channel_map`), the exact
    ``genotype``/``sex`` value maps (``GENOTYPE_MAP``/``SEX_MAP``), and
    ``ANIMAL_METADATA``. Completes the ``load_samples_config`` → ``resolve_samples_config``
    → ``apply_samples_config`` lifecycle, and should be called at the start of every
    Snakemake script that loads WindowAnalysisResults or resolves channel names.

    The ``genotype``/``sex`` value maps are set **completely**: a dataset that omits a
    ``GENOTYPE_MAP``/``SEX_MAP`` block resets that map to its module default
    (:data:`~neurodent.constants.DEFAULT_GENOTYPE_MAP` / :data:`~neurodent.constants.DEFAULT_SEX_MAP`),
    so applying config A then config B in the same process never leaks A's map into B.
    ``CHANNEL_MAP`` and ``ANIMAL_METADATA`` remain sticky (only updated when present) —
    every real dataset declares both, and a stale ``ANIMAL_METADATA`` surfaces loudly as a
    ``KeyError`` rather than a silent mis-normalization.

    Args:
        samples_config (dict): Configuration dictionary loaded from samples.json
    """
    from neurodent import constants
    from neurodent.core import metadata as metadata_module

    # Channels: the flat CHANNEL_MAP is the single source of truth. set_channel_map()
    # derives CHANNEL_ABBREVS / CHANNEL_ABBREV_BY_RAW / DF_SORT_ORDER / standardization target
    # / LOF channels from it. A dataset declares its channels under `channels`.
    channels = samples_config.get("channels")
    if channels:
        constants.set_channel_map(channels)
    # Exact value maps for the `sex` / `genotype` metadata fields (parallel mechanisms);
    # applied before load_animal_metadata below so the normalization picks them up.
    # Assigned UNCONDITIONALLY (complete, not sticky): a dataset that omits a block resets
    # that map to its module default, so applying config A then config B in one process
    # never leaks A's map into B (which, under strict normalization, would wrongly raise).
    # Deep-copied to avoid aliasing the config dict or the canonical default.
    constants.SEX_MAP = copy.deepcopy(samples_config.get("SEX_MAP", constants.DEFAULT_SEX_MAP))
    constants.GENOTYPE_MAP = copy.deepcopy(samples_config.get("GENOTYPE_MAP", constants.DEFAULT_GENOTYPE_MAP))

    # Categorical plot/sort order, opt-in per column. Only the columns a dataset actually
    # declares are replaced; everything else keeps its module default.
    #
    # Deliberately NOT derived from GENOTYPE_MAP, which would look like the parallel to
    # set_channel_map but is not one. CHANNEL_MAP is documented as a single source of truth
    # and every shipped dataset declares it, whereas GENOTYPE_MAP's documented default is
    # an empty passthrough and only one of the six shipped configs declares one. Deriving
    # the order from it would set the order to [] for the other five, and for the two that
    # do declare it would impose their key order: arx_parv lists KO before WT, which would
    # flip a 33-animal dataset's difference-heatmap baseline from WT to KO, reverse every
    # map's sign and swap its colours. Opt-in is the only form with no blast radius.
    #
    # Mutated in place rather than rebound, matching how set_channel_map updates the
    # "channel" entry, so modules that already imported the dict object see the change.
    plot_order = samples_config.get("plot_order")
    if plot_order:
        unknown = set(plot_order) - set(constants.DF_SORT_ORDER)
        if unknown:
            raise ValueError(
                f"plot_order declares unknown column(s) {sorted(unknown)}; "
                f"valid columns are {sorted(constants.DF_SORT_ORDER)}."
            )
        for column, order in plot_order.items():
            if not isinstance(order, (list, tuple)) or not order:
                raise ValueError(f"plot_order['{column}'] must be a non-empty list.")
            constants.DF_SORT_ORDER[column] = list(order)

    # New: ANIMAL_METADATA for sex/genotype enrichment (required)
    if "ANIMAL_METADATA" in samples_config:
        constants.ANIMAL_METADATA = metadata_module.load_animal_metadata(samples_config)


def deep_merge_dict(base: dict, override: dict) -> dict:
    """Recursively merge override dict into base dict.

    This function performs a deep merge, recursively merging nested dictionaries.
    Non-dict values in override will replace corresponding values in base.

    Used in the Snakefile to merge dataset-specific configurations into the main
    configuration, allowing any nested parameter to be overridden.

    Args:
        base: Base dictionary to merge into
        override: Dictionary with override values

    Returns:
        Merged dictionary with values from both base and override

    Examples:
        >>> base = {"a": 1, "b": {"c": 2, "d": 3}}
        >>> override = {"b": {"d": 4, "e": 5}, "f": 6}
        >>> deep_merge_dict(base, override)
        {'a': 1, 'b': {'c': 2, 'd': 4, 'e': 5}, 'f': 6}

        Real-world config merge::

            # Main config
            base = {
                "samples": {"quality_filter": {"exclude_unknown": True}},
                "analysis": {
                    "war_generation": {
                        "skip_sessions": ["*bad*"],
                        "lro_kwargs": {"multiprocess_mode": "dask"}
                    }
                }
            }

            # Dataset override
            override = {
                "samples": {"samples_file": "config/custom.json"},
                "analysis": {
                    "war_generation": {
                        "pattern": "{index}.rhd",
                        "lro_kwargs": {"extract_func": "read_intan"}
                    }
                }
            }

            # Result preserves nested values from both
            merged = deep_merge_dict(base, override)
            # merged["samples"]["quality_filter"]["exclude_unknown"] == True (preserved)
            # merged["samples"]["samples_file"] == "config/custom.json" (added)
            # merged["analysis"]["war_generation"]["skip_sessions"] == ["*bad*"] (preserved)
            # merged["analysis"]["war_generation"]["pattern"] == "{index}.rhd" (added)
            # merged["analysis"]["war_generation"]["lro_kwargs"]["multiprocess_mode"] == "dask" (preserved)
            # merged["analysis"]["war_generation"]["lro_kwargs"]["extract_func"] == "read_intan" (added)

    Note:
        This function does NOT mutate the input dictionaries - it returns a new dict.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            # Recursively merge nested dictionaries
            result[key] = deep_merge_dict(result[key], value)
        else:
            # Override value (or add new key)
            result[key] = value
    return result


def merge_dataset_config(config: dict, dataset: str, datasets_dir="config/datasets"):
    """Deep-merge a dataset's config file into a base pipeline config.

    Resolves ``{datasets_dir}/{dataset}.yaml``, parses it, and deep-merges it into
    ``config`` (dataset values win). Shared by the Snakemake workflow and
    standalone tools so the two never drift on how a dataset config is applied.

    Args:
        config (dict): Base pipeline config (already loaded, e.g. from config.yaml
            + config.local.yaml).
        dataset (str): Dataset name (the ``config/datasets/{name}.yaml`` stem).
        datasets_dir (str | Path): Directory holding dataset config files.

    Returns:
        tuple[dict, dict]: ``(merged_config, dataset_config)`` where
        ``dataset_config`` is the raw parsed dataset file (useful for logging the
        overrides that were applied).

    Raises:
        FileNotFoundError: If the dataset config file does not exist; the message
            lists the available datasets.
    """
    import yaml

    datasets_dir = Path(datasets_dir)
    dataset_config_file = datasets_dir / f"{dataset}.yaml"
    if not dataset_config_file.exists():
        available = sorted(p.stem for p in datasets_dir.glob("*.yaml")) if datasets_dir.is_dir() else []
        raise FileNotFoundError(
            f"Dataset config file not found: {dataset_config_file}\n"
            f"Available datasets: {', '.join(available) if available else 'None'}"
        )
    with open(dataset_config_file, "r") as f:
        dataset_config = yaml.safe_load(f) or {}
    return deep_merge_dict(config, dataset_config), dataset_config


def load_dataset_config(
    dataset: str,
    config_path="config/config.yaml",
    local_path="config/config.local.yaml",
    datasets_dir="config/datasets",
) -> dict:
    """Assemble the merged pipeline config for a dataset, outside Snakemake.

    Reproduces the Snakefile's config assembly for standalone scripts: load the
    base ``config.yaml``, deep-merge ``config.local.yaml`` when it parses to a
    dict, then deep-merge ``config/datasets/{dataset}.yaml`` (via
    :func:`merge_dataset_config`). Uses the same :func:`deep_merge_dict` as the
    workflow so a standalone tool and the pipeline resolve identical config.

    Note: unlike the Snakefile, this does not run the ``config.schema.yaml``
    validation (which requires Snakemake); callers that need strict validation
    should validate separately.

    Args:
        dataset (str): Dataset name (``config/datasets/{name}.yaml`` stem).
        config_path (str | Path): Base config file.
        local_path (str | Path): Optional local-override file; ignored if missing
            or not a mapping.
        datasets_dir (str | Path): Directory holding dataset config files.

    Returns:
        dict: The merged pipeline config.

    Raises:
        FileNotFoundError: If ``config_path`` or the dataset config is missing.
    """
    import yaml

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Base config not found: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f) or {}

    local_path = Path(local_path)
    if local_path.exists():
        with open(local_path, "r") as f:
            local_config = yaml.safe_load(f)
        if isinstance(local_config, dict):
            config = deep_merge_dict(config, local_config)

    merged, _ = merge_dataset_config(config, dataset, datasets_dir=datasets_dir)
    return merged


EXECUTION_ONLY_KEYS = ("cluster", "temp_directory", "active_dataset")
"""Top-level config keys that decide how and where a job runs, never what it writes."""


def analysis_config(config: dict) -> dict:
    """Return the part of the pipeline config that can change what a rule writes.

    Every rule passes this to its job as the ``config`` param, instead of the whole config.
    Snakemake reruns a job when its params change, so a rule that passed the whole config
    reran on any edit to job sizes, the scratch directory or the dataset name, none of which
    changes an output. That is why finishing a run needed ``--rerun-triggers mtime input``.
    This copy leaves out the keys in ``EXECUTION_ONLY_KEYS``: ``cluster`` (job sizes),
    ``temp_directory`` and ``active_dataset``. A script that needs one of them reads it from
    ``snakemake.config``, which is not a rerun trigger.

    Args:
        config (dict): The merged pipeline config, as the Snakefile holds it.

    Returns:
        dict: A deep copy of ``config`` without the execution-only keys, with the remaining
        keys in their original order, so the params of a job do not change between runs.
    """
    return {
        key: copy.deepcopy(value)
        for key, value in config.items()
        if key not in EXECUTION_ONLY_KEYS
    }


FILTER_STAGE_KEYS = (
    ("analysis", "fragment_filter_config"),
    ("analysis", "autoreject_filter"),
    ("analysis", "channel_filter_config", "manual"),
    ("analysis", "channel_filter_config", "lof", "reject_lof_threshold"),
    ("analysis", "channel_filter_config", "lof", "reject_channels"),
    ("analysis", "channel_filter_config", "lof", "min_valid_channels"),
)
"""Config entries that only the filter rules and the rules after them read.

war_generation reads ``analysis.war_generation``, ``analysis.frequency_domain_spike_detection``,
``overrides`` and, of ``analysis.channel_filter_config``, only ``lof.lof_chunk_duration_s``;
war_standardize reads ``analysis.standardization``. Neither reads these.
"""


def pre_filter_config(config: dict) -> dict:
    """Return the analysis config without the filter settings, for the rules before the filters.

    war_generation and war_standardize pass this to their jobs as the ``config`` param: the
    :func:`analysis_config` copy without the entries of :data:`FILTER_STAGE_KEYS`. They used to pass
    :func:`analysis_config` itself. Snakemake reruns a job when its params change, so choosing the
    autoreject configuration, switching ``autoreject_mode``, or changing a fragment filter or LOF
    threshold after the WARs existed reran every war_generation job under the default rerun
    triggers, hours of work that changed no WAR. Now such a change reruns the filter rules and the
    rules after them only. Their scripts read the config from this param, so they cannot read an
    entry left out here.

    Args:
        config (dict): The merged pipeline config, as the Snakefile holds it.

    Returns:
        dict: A deep copy of ``config`` without the execution-only keys and the filter-stage
        entries, every other key in its original order. A section whose entries were all left out
        stays, empty.
    """
    out = analysis_config(config)
    for path in FILTER_STAGE_KEYS:
        parent = out
        for key in path[:-1]:
            parent = parent.get(key) if isinstance(parent, dict) else None
        if isinstance(parent, dict):
            parent.pop(path[-1], None)
    return out


AUTOREJECT_KEYS = (
    ("analysis", "war_generation", "compute_windowed_analysis", "autoreject"),
    ("analysis", "autoreject_filter"),
    ("analysis", "channel_filter_config", "manual", "autoreject_mode"),
)
"""Where the autoreject settings live. :func:`check_autoreject_config` refuses other keys naming autoreject."""


def _names_autoreject(key) -> bool:
    """Whether a config key names autoreject, ignoring case and separators."""
    return "autorej" in re.sub(r"[^a-z]", "", str(key).lower())


def _misplaced_autoreject_keys(config: dict) -> list:
    """Return the dotted paths of the keys that name autoreject but are not in :data:`AUTOREJECT_KEYS`.

    Looks at the top-level keys and everywhere under ``analysis``, but not inside the settings
    themselves, whose own keys the schema checks.
    """
    found = []

    def walk(node, path):
        for key, value in node.items():
            here = path + (str(key),)
            if here in AUTOREJECT_KEYS:
                continue
            if _names_autoreject(key):
                found.append(".".join(here))
            elif isinstance(value, dict):
                walk(value, here)

    for key, value in config.items():
        if key == "analysis" and isinstance(value, dict):
            walk(value, ("analysis",))
        elif _names_autoreject(key):
            found.append(str(key))
    return found


def check_autoreject_config(config: dict) -> None:
    """Refuse autoreject settings the pipeline cannot run, when the Snakefile loads the config.

    ``analysis.war_generation.compute_windowed_analysis.autoreject.configurations`` must be "all"
    or names from ``autoreject_detector.grid_config_names()``. ``analysis.autoreject_filter.configuration``
    must be null or such a name, and one the WARs store: generation must store flags, and among
    them that configuration. ``analysis.channel_filter_config.manual.autoreject_mode`` "replace"
    leaves out the dataset config's bad_channels lists in favour of the autoreject flags, so it needs
    that configuration. Checking here makes a dry run refuse what war_generation or
    war_channel_filtering_manual would refuse later; war_fragment_filtering used to apply the
    configuration and no longer reads it.

    A key at the top level or under ``analysis`` whose name holds "autoreject" (case and separators
    ignored) and that is not one of :data:`AUTOREJECT_KEYS` is refused too, such as
    ``analysis.autoreject_filters``, ``channel_filter_config.lof.autoreject_mode`` or an
    ``autoreject`` entry of ``fragment_filter_config``. Such a key used to pass both the schema and
    this check, and the run then left autoreject off, or applied it where the evaluation does not,
    without a word.

    Args:
        config (dict): The merged pipeline config.

    Raises:
        ValueError: If a key naming autoreject is not one of the settings, a name is not in the
            grid, the filter's configuration is not among those generated, or replace mode has no
            configuration.
    """
    misplaced = _misplaced_autoreject_keys(config)
    if misplaced:
        raise ValueError(
            f"config key(s) {misplaced} name autoreject but are not autoreject settings, so the run would "
            f"ignore them or apply them elsewhere; the settings are {['.'.join(p) for p in AUTOREJECT_KEYS]}"
        )
    analysis = config.get("analysis") or {}
    configuration = (analysis.get("autoreject_filter") or {}).get("configuration")
    manual = (analysis.get("channel_filter_config") or {}).get("manual") or {}
    mode = manual.get("autoreject_mode", "add")
    generation = ((analysis.get("war_generation") or {}).get("compute_windowed_analysis") or {}).get("autoreject")
    generated = None
    if generation is not None or configuration is not None:
        from neurodent.results.autoreject_detector import grid_config_names

        grid = grid_config_names()
    if generation is not None:
        names = (generation or {}).get("configurations", "all") if isinstance(generation, dict) else "all"
        generated = grid if names in (None, "all") else list(names)
        unknown = [name for name in generated if name not in grid]
        if unknown:
            raise ValueError(
                f"analysis.war_generation.compute_windowed_analysis.autoreject.configurations names {unknown}, "
                "which are not autoreject configurations; choose from autoreject_detector.grid_config_names()"
            )
    if configuration is not None:
        if configuration not in grid:
            raise ValueError(
                f"analysis.autoreject_filter.configuration {configuration!r} is not an autoreject "
                "configuration; choose one from autoreject_detector.grid_config_names()"
            )
        if generated is None:
            raise ValueError(
                f"analysis.autoreject_filter.configuration is {configuration!r}, but "
                "analysis.war_generation.compute_windowed_analysis.autoreject is null, so the WARs "
                "store no autoreject flags"
            )
        if configuration not in generated:
            raise ValueError(
                f"analysis.autoreject_filter.configuration {configuration!r} is not among the "
                "configurations analysis.war_generation.compute_windowed_analysis.autoreject stores"
            )
    if mode == "replace" and configuration is None:
        raise ValueError(
            "analysis.channel_filter_config.manual.autoreject_mode 'replace' leaves out the dataset "
            "config's bad_channels lists in favour of the autoreject flags, so it needs "
            "analysis.autoreject_filter.configuration"
        )


def enumerate_cohort(samples_config: dict) -> list:
    """Return the ordered, de-duplicated list of animal ids in a samples config.

    Mirrors the Snakefile's cohort enumeration: read ids from the unified
    ``animals`` list. Shared with standalone tools (e.g. the labeling cohort
    bundler) so they iterate the same animals as the pipeline.

    Args:
        samples_config (dict): Samples config (expanded or not) containing an
            ``animals`` list of ``{"id": ...}`` dicts.

    Returns:
        list[str]: Animal ids, order-preserving, duplicates removed.

    Raises:
        KeyError: If the samples config has no ``animals`` list.
    """
    if "animals" not in samples_config:
        raise KeyError("Samples config must contain an 'animals' list")
    ids = {}
    for entry in samples_config["animals"]:
        ids.setdefault(entry["id"], None)
    return list(ids)


def _validate_unique_animal_ids(animals_list: list) -> None:
    """Raise if two animal entries share an id, or slugify to the same id.

    Duplicate ids parse today and corrupt silently. The first entry wins identity while
    the last wins behaviour, so one animal's pattern is applied under another's metadata,
    and the Snakefile emits one folder tuple per entry while de-duplicating its animal
    list, so the surviving animal loads the same files twice. Nothing downstream notices:
    the config schema declares ``samples_data`` as a bare object, and the post-merge
    duplicate-animalday check passes because the merge has already collapsed them.

    Slug collisions matter for the same reason. ``results/wars/{animal}`` is keyed on the
    slug, so ``IQ-118`` and ``IQ 118`` are distinct ids that overwrite each other's output.

    Args:
        animals_list: Animal entries AFTER the exclude filter. Excluded entries are
            documentation only and may legitimately repeat an active id.

    Raises:
        ValueError: If any id or slug appears more than once.
    """
    from neurodent.core.utils import slugify

    seen_ids = {}
    seen_slugs = {}
    for index, animal in enumerate(animals_list):
        animal_id = animal.get("id")
        if animal_id is None:
            raise ValueError(f"Animal entry at position {index} has no 'id'")

        if animal_id in seen_ids:
            raise ValueError(
                f"Duplicate animal id {animal_id!r} at positions {seen_ids[animal_id]} and "
                f"{index}. Two entries sharing an id do not merge: the first supplies the "
                f"metadata and the last supplies the pattern and lro_kwargs, and the animal "
                f"then loads one source twice while the other is silently dropped. Give each "
                f"entry a distinct id, or mark one 'exclude: true'."
            )
        seen_ids[animal_id] = index

        slug = slugify(animal_id, allow_unicode=True)
        if slug in seen_slugs:
            other = animals_list[seen_slugs[slug]]["id"]
            raise ValueError(
                f"Animal ids {other!r} and {animal_id!r} both slugify to {slug!r}. Output "
                f"paths are keyed on the slug, so these two animals would overwrite each "
                f"other's results. Give them ids that differ by more than punctuation or case."
            )
        seen_slugs[slug] = index


# The keys a per-animal ``sources`` entry may carry. load_animal_recordings reads exactly
# these from each source, so any other key would be dropped without a word.
SOURCE_KEYS = frozenset({"pattern", "lro_kwargs", "manual_datetime", "skip_sessions", "channel_subset"})


def _check_channel_subset(value, where: str) -> None:
    """Raise unless a channel_subset is null or a non-empty list of channel names.

    A bare string used to be accepted and only failed later, inside the split, as one
    "not found" per character of the string.

    Args:
        value: The configured channel_subset.
        where: Names the animal, and the source if there is one, for the error message.

    Raises:
        ValueError: If the value is neither null nor a non-empty list of strings, or lists
            a channel twice.
    """
    if value is None:
        return
    if not isinstance(value, list) or not value or not all(isinstance(c, str) for c in value):
        raise ValueError(
            f"{where}: channel_subset must be null or a non-empty list of channel names, "
            f"got {value!r}."
        )
    repeated = sorted({c for c in value if value.count(c) > 1})
    if repeated:
        raise ValueError(f"{where}: channel_subset lists {repeated} more than once.")


def _validate_source_specs(animals_list: list) -> None:
    """Raise if an animal's ``sources`` entries would be misread by the loader.

    The loader reads the keys in ``SOURCE_KEYS`` from each source and nothing else, so a
    misspelled or misplaced key used to change what loaded without any message. The
    likeliest is ``datetimes_are_start`` written beside the pattern: nothing reads it there,
    the dataset default applies instead, and the source's manual times can be read as the
    wrong end of each file.

    Args:
        animals_list: Animal entries after the exclude filter.

    Raises:
        ValueError: If ``sources`` is present but is not a non-empty list, if a source is not
            a mapping, if a source has a key outside ``SOURCE_KEYS``, or if a channel_subset on
            the animal or on a source is neither null nor a non-empty list of strings.
    """
    for animal in animals_list:
        animal_id = animal.get("id")
        if "channel_subset" in animal:
            _check_channel_subset(animal["channel_subset"], f"animal {animal_id!r}")
        if "sources" not in animal:
            continue
        sources = animal["sources"]
        if not isinstance(sources, list) or not sources:
            raise ValueError(
                f"animal {animal_id!r}: sources must be a non-empty list of source entries, "
                f"got {sources!r}. Remove the key to load from the animal's own pattern."
            )
        for index, source in enumerate(sources):
            where = f"animal {animal_id!r}, source {index}"
            if not isinstance(source, dict):
                raise ValueError(f"{where}: a source must be a mapping of keys, got {source!r}.")
            unknown = sorted(set(source) - SOURCE_KEYS)
            if unknown:
                hint = ""
                if "datetimes_are_start" in unknown:
                    hint = " datetimes_are_start belongs inside the source's lro_kwargs."
                raise ValueError(
                    f"{where}: unknown key(s) {unknown}. A source may carry only "
                    f"{sorted(SOURCE_KEYS)}, and anything else would be ignored.{hint}"
                )
            if "channel_subset" in source:
                _check_channel_subset(source["channel_subset"], where)


def resolve_source_subset(animal_subset, source_spec):
    """The channels one source of an animal is split down to, or None when it is not split.

    Splitting is decided per source, because whether a file holds several animals is a
    property of that file, not of the animal or of the format it was saved in. A source's
    own ``channel_subset`` wins, and an explicit null there means its files hold this animal
    alone. A source without the key inherits the animal's, the way it inherits the animal's
    pattern, reader settings and times.

    Args:
        animal_subset: The animal-level ``channel_subset``, or None when there is none.
        source_spec: One entry of the animal's ``sources``, or None for an animal without
            sources.

    Returns:
        list[str] | None: The channel list to split to, or None to load every channel.
    """
    if source_spec and "channel_subset" in source_spec:
        return source_spec["channel_subset"]
    return animal_subset


def _split_subsets(animal: dict) -> list:
    """Every channel list one animal is split to, one per source that is split."""
    animal_subset = animal.get("channel_subset")
    subsets = (resolve_source_subset(animal_subset, s) for s in animal.get("sources") or [None])
    return [s for s in subsets if s is not None]


def expand_animals_config(samples_config: dict) -> dict:
    """Expand the unified ``animals`` list into pipeline keys.

    When the samples config contains an ``animals`` key (a list of animal
    dicts), this function produces:

    * ``ANIMAL_METADATA`` – list of ``{id, genotype, sex, ...}`` dicts
    * ``manual_datetimes`` – animal_id → datetime string mapping
    * ``bad_channels`` – animal_id → {session → [channels]} mapping
      (built from per-animal ``bad_channels`` entries)
    * ``_animal_overrides`` – animal_id → per-animal overrides dict (pattern,
      lro_kwargs)
    * ``_animal_channel_subsets`` – animal_id → channel list mapping (for joint sessions)
    * ``_animal_groups`` – animal_id → group string mapping (for joint sessions)

    ``data_root`` is the canonical path key.  If the legacy key
    ``data_parent_folder`` is present it is migrated to ``data_root``.

    If ``animals`` is not present the config is returned unchanged (a deep
    copy is always made so the caller never sees mutations).

    Parameters
    ----------
    samples_config : dict
        Samples configuration loaded from a ``samples_*.json`` file.

    Returns
    -------
    dict
        Expanded configuration with pipeline keys populated.

    Raises
    ------
    ValueError
        If two animals share an id or slug, if a ``sources`` entry carries a key the loader
        would ignore (see ``SOURCE_KEYS``), if a channel_subset is neither null nor a list of
        distinct channel names, if an animal declares a group but splits nothing, or if two
        animals of one group claim the same channel. Excluded animals are not checked.

    Examples
    --------
    Minimal config with two animals::

        >>> cfg = expand_animals_config({
        ...     "data_root": "/data",
        ...     "animals": [
        ...         {"id": "A10", "genotype": "WT", "sex": "M"},
        ...         {"id": "F22", "genotype": "KO", "sex": "F"},
        ...     ],
        ... })
        >>> cfg["data_root"]
        '/data'
        >>> "A10" in dict([(e["id"], e) for e in cfg["ANIMAL_METADATA"]])
        True

    Per-animal overrides::

        >>> cfg = expand_animals_config({
        ...     "data_root": "/data",
        ...     "animals": [
        ...         {"id": "X1", "genotype": "WT", "sex": "M",
        ...          "pattern": "{data_root}/custom/{animal}_{index}.rhd",
        ...          "lro_kwargs": {"mode": "si"},
        ...          "manual_datetime": "2025-01-01 10:00:00"},
        ...     ],
        ... })
        >>> cfg["_animal_overrides"]["X1"]["pattern"]
        '{data_root}/custom/{animal}_{index}.rhd'
        >>> cfg["manual_datetimes"]["X1"]
        '2025-01-01 10:00:00'

    Bad channels (list format for all sessions)::

        >>> cfg = expand_animals_config({
        ...     "data_root": "/data",
        ...     "animals": [
        ...         {"id": "A10", "genotype": "WT", "sex": "M",
        ...          "bad_channels": ["LHip", "RHip"]},
        ...     ],
        ... })
        >>> cfg["bad_channels"]["A10"]
        {'_all': ['LHip', 'RHip']}

    Bad channels (dict format for per-session)::

        >>> cfg = expand_animals_config({
        ...     "data_root": "/data",
        ...     "animals": [
        ...         {"id": "A10", "genotype": "WT", "sex": "M",
        ...          "bad_channels": {"Session1": ["LHip"], "Session2": ["RMot"]}},
        ...     ],
        ... })
        >>> cfg["bad_channels"]["A10"]
        {'Session1': ['LHip'], 'Session2': ['RMot']}

    Joint sessions with a channel subset::

        >>> cfg = expand_animals_config({
        ...     "data_root": "/data",
        ...     "animals": [
        ...         {"id": "A10", "genotype": "WT", "sex": "M",
        ...          "channel_subset": ["Ch0", "Ch1", "Ch2", "Ch3"]},
        ...     ],
        ... })
        >>> cfg["_animal_channel_subsets"]["A10"]
        ['Ch0', 'Ch1', 'Ch2', 'Ch3']

    Joint sessions with group::

        >>> cfg = expand_animals_config({
        ...     "data_root": "/data",
        ...     "animals": [
        ...         {"id": "A10", "genotype": "WT", "sex": "M",
        ...          "channel_subset": ["Ch0", "Ch1"],
        ...          "group": "SharedGroup"},
        ...     ],
        ... })
        >>> cfg["_animal_groups"]["A10"]
        'SharedGroup'
    """
    result = copy.deepcopy(samples_config)

    # Migrate legacy data_parent_folder → data_root
    if "data_parent_folder" in result and "data_root" not in result:
        result["data_root"] = result.pop("data_parent_folder")

    if "animals" not in result:
        return result

    # Filter out excluded animals from the working list and from result["animals"]
    # so downstream consumers (e.g. the Snakefile) don't need their own exclude check.
    # The excluded entries are preserved in the on-disk samples.json for documentation.
    animals_list = [a for a in result["animals"] if not a.get("exclude", False)]
    result["animals"] = animals_list
    _validate_unique_animal_ids(animals_list)

    # Keys that are per-animal overrides (not core metadata)
    _OVERRIDE_KEYS = {"pattern", "lro_kwargs", "sources", "skip_sessions", "manual_datetime", "datetimes_are_start", "bad_channels", "exclude", "channel_subset", "group"}
    _METADATA_SKIP = _OVERRIDE_KEYS  # excluded from ANIMAL_METADATA entries

    # --- Build ANIMAL_METADATA ---
    if "ANIMAL_METADATA" not in result:
        result["ANIMAL_METADATA"] = []
    existing_ids = {e["id"] for e in result["ANIMAL_METADATA"]}

    for animal in animals_list:
        if animal["id"] not in existing_ids:
            meta_entry = {k: v for k, v in animal.items() if k not in _METADATA_SKIP}
            result["ANIMAL_METADATA"].append(meta_entry)
            existing_ids.add(animal["id"])

    # --- Build manual_datetimes ---
    if "manual_datetimes" not in result:
        result["manual_datetimes"] = {}
    for animal in animals_list:
        if "manual_datetime" in animal:
            result["manual_datetimes"][animal["id"]] = animal["manual_datetime"]

    # --- Build bad_channels ---
    if "bad_channels" not in result:
        result["bad_channels"] = {}
    for animal in animals_list:
        if "bad_channels" in animal:
            bc = animal["bad_channels"]
            if isinstance(bc, list):
                # List format: channels bad across all sessions
                result["bad_channels"][animal["id"]] = {"_all": bc}
            elif isinstance(bc, dict):
                # Dict format: session → bad channels mapping
                result["bad_channels"][animal["id"]] = bc

    # --- Build _animal_channel_subsets and _animal_groups ---
    animal_channel_subsets: dict[str, list[str]] = {}
    animal_groups: dict[str, str] = {}

    _validate_source_specs(animals_list)
    split_subsets = {animal["id"]: _split_subsets(animal) for animal in animals_list}

    for animal in animals_list:
        if "channel_subset" in animal:
            animal_channel_subsets[animal["id"]] = animal["channel_subset"]
        if "group" in animal:
            animal_groups[animal["id"]] = animal["group"]

    # A group only names the shared files that split sources are found in. On an animal
    # with nothing to split it would be silently unused.
    for animal_id, group_name in animal_groups.items():
        if not split_subsets[animal_id]:
            raise ValueError(
                f"animal {animal_id!r} declares group {group_name!r} but no channel_subset, on "
                "the animal or on any of its sources, so nothing would be split out of the "
                "group's files. Give it the channels it owns, or remove the group."
            )

    # Animals of one group are split out of the same files, so no two may claim one channel.
    # Every split source counts, including a source's own list.
    groups_to_animals: dict[str, list[str]] = {}
    for animal_id, group_name in animal_groups.items():
        groups_to_animals.setdefault(group_name, []).append(animal_id)
    for group_name, animal_ids in groups_to_animals.items():
        seen_channels: dict[str, str] = {}  # channel -> first animal_id
        for animal_id in animal_ids:
            owned = {channel for subset in split_subsets[animal_id] for channel in subset}
            for channel in sorted(owned):
                if channel in seen_channels:
                    raise ValueError(
                        f"Channel '{channel}' is assigned to both '{seen_channels[channel]}' "
                        f"and '{animal_id}' in group '{group_name}'. "
                        f"Animals in the same joint recording cannot share channels."
                    )
                seen_channels[channel] = animal_id

    if animal_channel_subsets:
        result["_animal_channel_subsets"] = animal_channel_subsets
    if animal_groups:
        result["_animal_groups"] = animal_groups

    # --- Build _animal_overrides ---
    overrides: dict[str, dict] = {}
    for animal in animals_list:
        animal_overrides = {}
        for key in ("pattern", "lro_kwargs", "sources", "skip_sessions"):
            if key in animal:
                animal_overrides[key] = animal[key]
        # Propagate datetimes_are_start into lro_kwargs override
        if "datetimes_are_start" in animal:
            lro_kw = animal_overrides.setdefault("lro_kwargs", {})
            lro_kw.setdefault("datetimes_are_start", animal["datetimes_are_start"])
        if animal_overrides:
            overrides[animal["id"]] = animal_overrides
    if overrides:
        result["_animal_overrides"] = overrides

    return result


def apply_path_overrides(base_config: dict, overrides: dict) -> dict:
    """Apply path-based overrides to a config dictionary using deep merge.

    This function allows overriding nested configuration values using dotted path notation,
    enabling flexible session-specific, animal-specific, or other granular overrides in the
    Snakemake pipeline.

    Args:
        base_config: Base configuration dictionary
        overrides: Dict mapping dotted paths to values
                  e.g., {"analysis.war_generation.pattern": "{index}.EDF"}

    Returns:
        Merged configuration with overrides applied

    Raises:
        KeyError: If a path references a non-dict intermediate value
        ValueError: If override path is empty or malformed

    Examples:
        Basic usage with nested paths::

            >>> config = {"analysis": {"war_generation": {"pattern": "{index}"}}}
            >>> overrides = {"analysis.war_generation.pattern": "{index}.EDF"}
            >>> result = apply_path_overrides(config, overrides)
            >>> result["analysis"]["war_generation"]["pattern"]
            '{index}.EDF'

        Creating new nested keys::

            >>> config = {"existing": "value"}
            >>> overrides = {"new.nested.key": "new_value"}
            >>> result = apply_path_overrides(config, overrides)
            >>> result["new"]["nested"]["key"]
            'new_value'

        Real-world session-specific override::

            # Base dataset config
            config = {
                "analysis": {
                    "war_generation": {
                        "pattern": "{index}",
                        "lro_kwargs": {"mode": "si"}
                    }
                }
            }

            # Session-specific overrides for EDF format
            overrides = {
                "analysis.war_generation.pattern": "{index}.EDF",
                "analysis.war_generation.lro_kwargs.mode": "mne",
                "analysis.war_generation.lro_kwargs.extract_func": "read_raw_edf"
            }

            result = apply_path_overrides(config, overrides)
            # result["analysis"]["war_generation"]["pattern"] == "{index}.EDF"
            # result["analysis"]["war_generation"]["lro_kwargs"]["extract_func"] == "read_raw_edf"
            # result["analysis"]["war_generation"]["lro_kwargs"]["mode"] == "mne" (overridden)

    Note:
        This function does NOT mutate the input config - it returns a new deep copy.
    """
    if not overrides:
        return copy.deepcopy(base_config)

    result = copy.deepcopy(base_config)

    for path, value in overrides.items():
        if not path:
            raise ValueError("Override path cannot be empty")

        keys = path.split('.')
        target = result

        # Navigate to the parent of the target key
        for key in keys[:-1]:
            if key not in target:
                target[key] = {}
            elif not isinstance(target[key], dict):
                raise KeyError(
                    f"Cannot override '{path}': intermediate key '{key}' "
                    f"is {type(target[key]).__name__}, not dict"
                )
            target = target[key]

        # Set the value
        target[keys[-1]] = value

    return result


def format_config_value(value, indent=4):
    """Format a config value for display (handles nested dicts, lists, etc.)."""
    spaces = " " * indent
    if isinstance(value, dict):
        if not value:
            return "{}"
        lines = []
        for k, v in value.items():
            formatted_val = format_config_value(v, indent + 2)
            if "\n" in formatted_val:
                lines.append(f"{spaces}{k}:")
                lines.append(formatted_val)
            else:
                lines.append(f"{spaces}{k}: {formatted_val}")
        return "\n".join(lines)
    elif isinstance(value, list):
        if not value:
            return "[]"
        return f"[{', '.join(repr(v) for v in value)}]"
    elif isinstance(value, str):
        return f'"{value}"'
    elif value is None:
        return "null"
    else:
        return str(value)

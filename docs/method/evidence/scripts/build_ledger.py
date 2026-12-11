"""Build auditable experiment and source-index tables from repository evidence."""

import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ledger.common import OUT, RUN_FIELDS, LINK_FIELDS, OBS_FIELDS
from ledger.historical import build_legacy, configs_by_instance, build_eval_observations, build_heterogeneous_evals, build_config_crosswalk, build_auxiliary_source_crosswalk
from ledger.runs import add_p125_runs, add_december_snapshots, add_top8_runs
from ledger.experiments import add_new8_run, add_matrix64, add_historic_config_runs
from ledger.posttrain import add_foreground_runs, add_latest_posttrain_runs


def dump(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def main():
    runs, links, observations = [], [], []
    old_runs, old_links = build_legacy(configs_by_instance())
    runs.extend(old_runs)
    links.extend(old_links)
    build_config_crosswalk(links)
    observations.extend(build_eval_observations(runs, links))
    build_heterogeneous_evals(links)
    add_new8_run(runs, links, observations)
    add_matrix64(runs, links, observations)
    add_foreground_runs(runs, links, observations)
    add_top8_runs(runs, links, observations)
    add_historic_config_runs(runs, links)
    add_p125_runs(runs, links, observations)
    add_latest_posttrain_runs(runs, links, observations)
    add_december_snapshots(runs, links, observations)
    build_auxiliary_source_crosswalk(links)
    dump(OUT / "experiment_ledger.csv", RUN_FIELDS, runs)
    dump(OUT / "source_links.csv", LINK_FIELDS, links)
    dump(OUT / "evaluation_observations.csv", OBS_FIELDS, observations)
    print(f"runs={len(runs)} source_links={len(links)} evaluation_observations={len(observations)}")


if __name__ == "__main__":
    main()

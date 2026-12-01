#!/usr/bin/env python3
"""Run migrated E0 traditional baselines from the extra/2 experiment suite."""

from migrate_44tasks_to_157tasks import run_single_experiment_entry


if __name__ == "__main__":
    run_single_experiment_entry("e0_traditional")

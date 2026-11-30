#!/usr/bin/env bash
# Preserve the existing launcher path for the source-QA experiment.
exec bash "$(dirname "$0")/run_cp5_and_evaluation.sh" "$@"

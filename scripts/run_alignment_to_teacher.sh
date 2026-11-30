#!/usr/bin/env bash
# Preserve the existing launcher path for the source-QA experiment.
exec bash "$(dirname "$0")/run_alignment_to_cp4.sh" "$@"

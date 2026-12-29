#!/usr/bin/env bash

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

if [ -z "$AGNOS_VERSION" ]; then
  export AGNOS_VERSION="20.8"

  # A rebuild of the same version, like sunnypilot's 20.8-sunnypilot.1, is fine as it is. Don't flash over it.
  if [ -r /VERSION ] && [[ "$(< /VERSION)" == "$AGNOS_VERSION"-* ]]; then
    AGNOS_VERSION="$(< /VERSION)"
  fi
fi

export STAGING_ROOT="/data/safe_staging"

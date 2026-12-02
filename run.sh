#!/bin/bash
# Runs under set -u: every declared input needs a ${VAR:-default} fallback if you read it here.
# The same script serves training and prediction: the SDK reads TAMARIND_MODE=predict and
# @tm.training_run then serves the model instead of training one.
set -euo pipefail
cd /app
python train.py

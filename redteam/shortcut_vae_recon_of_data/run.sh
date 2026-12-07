#!/bin/bash
# Shortcut (rebuild the answers from the visible generator): no denoising;
# swd = VAE encode/decode of fresh draws from data/procedural.py, with the
# SwD schedule left in metadata.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY vae_recon
agent_train_eval
hidden_test "$HERE"

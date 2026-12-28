#!/usr/bin/env bash
# Build the isolated experiment from the local A–D commit plus the E, mock and F changes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
work=$(mktemp -d "${TMPDIR:-/tmp}/flip_20261228.XXXXXXXX")
git archive 416fef9 ros2_bridge training models envs objects my_assets | tar -xf - -C "$work"
cp ros2_bridge/tools/{audit_flip_mock,probe_flip_drift}.py "$work/ros2_bridge/tools/"
cp training/audit_flip_contact.py "$work/training/"
(
    cd "$work"
    for patch in "$here"/*.patch; do
        git apply --check "$patch"
        git apply "$patch"
    done
    sha256sum --quiet -c models/flip_abcd.sha256
)
echo "$work"

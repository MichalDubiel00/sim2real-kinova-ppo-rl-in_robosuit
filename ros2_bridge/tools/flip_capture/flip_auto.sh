#!/bin/bash
source /opt/ros/humble/setup.bash || exit 1
exec /usr/bin/python3 -u "$(dirname "$0")/record_flip_auto.py" "$@"

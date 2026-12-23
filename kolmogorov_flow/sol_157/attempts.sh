#!/bin/bash
# Source from a Code 157 submit script. queued <job name> prints the id of this user's pending or running job with that
# name (a rerun never submits a duplicate); over_limit <log> <job name> succeeds once that job has been submitted 3
# times (submissions are appended to <log>), so a job that keeps failing stops its chain with a message instead of
# being resubmitted forever.
queued() { squeue -h -u "$USER" -n "$1" -o %i 2>/dev/null | head -1; }
over_limit() { local n; n=$(grep -cxF -- "$2" "$1" 2>/dev/null || true); [ "${n:-0}" -ge 3 ]; }

#!/bin/bash
# stands in for sbatch inside a worker: the submitted script is added to the list of waiting work
exec /usr/bin/python3 "$(dirname "$(readlink -f "$0")")/pool.py" submit "$@"

#!/bin/sh
# runs every U9 script and stores the outputs in out/
set -e
cd "$(dirname "$0")"
python3 u9_certificate.py > out/u9_certificate.log 2>&1
python3 u9_bound_check.py > out/u9_bound_check.log 2>&1
python3 u9_bruteforce.py > out/u9_bruteforce.log 2>&1
python3 u9_explore.py > out/u9_explore.log 2>&1
python3 u9_power.py > out/u9_power.log 2>&1
python3 u9_table.py > out/u9_table.log 2>&1
echo ALL U9 RUNS DONE

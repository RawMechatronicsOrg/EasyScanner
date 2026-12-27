#!/bin/sh
# The firmware's logic, tested on the build machine: sh run.sh (Linux or WSL, any cc)
set -e
cd "$(dirname "$0")"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags="-O1 -g -fsanitize=undefined,address -Wall -Wextra -Werror -Ifake -I../main"
${CC:-cc} $flags plan_test.c ../main/plan.c -o "$out/plan"
${CC:-cc} $flags outputs_test.c ../main/outputs.c ../main/plan.c -o "$out/outputs"
"$out/plan"
"$out/outputs"

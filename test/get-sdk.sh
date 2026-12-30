#!/bin/sh
# Hermes' plugin SDK is not on PyPI, so the tests take it from the release that they run against.
# Usage: test/get-sdk.sh v1.1.2
set -eu
cd "$(dirname "$0")/.."
rm -rf .hermes
git clone --quiet --depth 1 --branch "$1" --filter=blob:none --sparse https://github.com/NousResearch/hermes-agent .hermes
git -C .hermes sparse-checkout set --no-cone /hermes_sdk/

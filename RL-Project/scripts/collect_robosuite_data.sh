#!/bin/bash
# Collect offline datasets from 9 Robosuite v1.5 tasks.
# Run in the robosuite-collect conda environment.
#
# Usage:
#   bash scripts/collect_robosuite_data.sh [episodes] [horizon]

set -euo pipefail

EPISODES=${1:-1000}
HORIZON=${2:-500}
OUTPUT_DIR="data/robosuite"

echo "======================================================="
echo "  Phase 1: Robosuite v1.5 Data Collection (9 Tasks)"
echo "======================================================="
echo "  Episodes per task: $EPISODES"
echo "  Horizon:           $HORIZON"
echo "  Output:            $OUTPUT_DIR"
echo "======================================================="
echo ""

cd "$(dirname "$0")/.."

cd tdmpc2-upstream/tdmpc2
python collect_robosuite.py \
    --output "../../${OUTPUT_DIR}" \
    --episodes "$EPISODES" \
    --horizon "$HORIZON" \
    --tasks Lift Stack PickPlace NutAssembly Door Wipe TwoArmLift TwoArmPegInHole TwoArmHandover

echo ""
echo "Data collection complete! Files saved to ${OUTPUT_DIR}/"
echo "Next step (in tdmpc2 env):"
echo "  python scripts/convert_h5_to_pt.py --input data/robosuite --output data/robosuite_pt --tasks Lift Stack PickPlace NutAssembly Door Wipe TwoArmLift TwoArmPegInHole TwoArmHandover"

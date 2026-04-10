#!/bin/bash
# Start AgentX v6 participant services: ml-agent (main) + all sub-agents
# Usage: bash start_participant.sh [--host HOST] [--port PORT] [--card-url URL]

BASE="$(cd "$(dirname "$0")" && pwd)"
MAIN_ARGS="$@"

HOST="0.0.0.0"
while [[ $# -gt 0 ]]; do
  case $1 in
    --host) HOST="$2"; shift 2;;
    *) shift;;
  esac
done

echo "Starting AgentX v6 sub-agents (host=$HOST)..."

declare -A agents=(
    ["critic-agent"]=8001
    ["error-agent"]=8002
    ["eda-agent"]=8003
    ["model-agent"]=8005
    ["ensemble-agent"]=8006
    ["hyperparameter-tuner"]=8007
    ["feature-engineer"]=8008
    ["threshold-optimizer"]=8009
    ["planner-agent"]=8010
    ["code-generator-agent"]=8011
    ["stacking-agent"]=8012
)

for svc in "${!agents[@]}"; do
    port=${agents[$svc]}
    cd "$BASE/$svc" && python server.py --host "$HOST" --port "$port" &
    echo "  $svc → port $port (PID $!)"
done

echo "Waiting for sub-agents to start..."
sleep 5

echo "Starting ml-agent (main)..."
cd "$BASE/ml-agent" && exec python server.py $MAIN_ARGS

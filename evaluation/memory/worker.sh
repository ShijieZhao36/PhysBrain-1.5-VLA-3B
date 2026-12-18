#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
kind=$1 root=$2 cache=$3 out=$4 task=$5 seed=$6 slot=$7 uuid=$8 port=$9
export CUDA_VISIBLE_DEVICES="$uuid"
unset PYTHONHOME PYTHONUSERBASE PYTHONEXECUTABLE EVAL_NUM
cd "$out"

if [[ $kind = policy || $kind = cpu ]]; then
    source "$root/policy_env.sh"
    export PYTHONPATH="$here/../..:$cache/dojo:$cache/dojo/XPolicyLab"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    options=()
    if [[ $kind = cpu ]]; then options+=(--cpu-test); fi
    exec python -B -u "$here/serve.py" "$root/model" "$task" "$seed" "${options[@]}"
fi

source "$root/sim/sim_env.sh" "$cache" "$out"
if [[ $kind = probe ]]; then
    exec "$SIMENV/bin/python" -B -u "$here/probe.py" "$port"
fi
export ROBODOJO_RUN_ID="$(basename "$(dirname "$(dirname "$out")")")_s$seed"
export ROBODOJO_SIM_GPU="$slot"
kit="--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --allow-root"
kit+=" --portable-root $OUT/kit_portable --ext-folder $EXT"
kit+=" --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8"
kit+=" --/renderer/multiGpu/enabled=false --/renderer/activeGpu=${10:-$slot} --/physics/cudaDevice=0"
if [[ $kind = kit ]]; then
    exec "$SIMENV/bin/python" -B -u "$here/kit_probe.py" --device_id "$slot" \
        --headless --enable_cameras --kit_args "$kit"
fi
client="$DOJO/src/eval_client/main.py"
if [[ -f "$out/probe_client.py" ]]; then
    export EVAL_NUM=5
    client="$out/probe_client.py"
fi
args=("$SIMENV/bin/python" -B -u "$client"
    --task_name "$task" --env_cfg_type arx_x5 --num_envs 5 --headless --enable_cameras
    --device_id "$slot" --kit_args "$kit" --policy_name PhysBrainVLA
    --host 127.0.0.1 --port "$port" --protocol ws --policy_server_url "ws://127.0.0.1:$port"
    --additional_info "ckpt_name=pb-default,action_type=joint" --seed "$seed")
if [[ $kind = help ]]; then exec "${args[@]}" --help; fi
[[ $kind = sim && -n $uuid && ! -e eval_result ]]
printf 'RUN_ID=%s CUDA_VISIBLE_DEVICES=%s ' "$ROBODOJO_RUN_ID" "$CUDA_VISIBLE_DEVICES"
printf '%q ' "${args[@]}"
printf '\n'
exec "${args[@]}"

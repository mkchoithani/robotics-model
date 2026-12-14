#!/usr/bin/env bash
# One-shot LIBERO pipeline for a fresh GPU pod (Ubuntu 22.04 CUDA base image). Runs unattended:
#   setup -> download LIBERO -> train meson0.1 (small) -> evaluate in the LIBERO simulator -> results -> stop pod
# Restart-safe: every stage is skipped if already done; training resumes from its newest checkpoint.
#
#   STEPS=30000 TRIALS=10 MAX_HOURS=8 bash scripts/pod/run_libero.sh
#
# Everything that must survive a stop lives on the volume: /workspace/{libero,run}. Progress: /workspace/run/STATE,
# full log: /workspace/run/pipeline.log, final summary: /workspace/run/results.md.
set -uo pipefail
# Optional per-run overrides on the volume (survive pod restarts), e.g. STEPS=12000
[ -f /workspace/OVERRIDES ] && . /workspace/OVERRIDES
STEPS=${STEPS:-30000}; BATCH=${BATCH:-128}; WORKERS=${WORKERS:-24}; TRIALS=${TRIALS:-10}
MAX_HOURS=${MAX_HOURS:-8}; SUITES=${SUITES:-"libero_spatial libero_object libero_goal libero_10"}
OPENPI_PIN=${OPENPI_PIN:-215abfb}
REPO=/workspace/robotics-model; DATA=/workspace/libero; RUN=/workspace/run; OPENPI=/root/openpi
mkdir -p "$RUN"; exec > >(tee -a "$RUN/pipeline.log") 2>&1
stage(){ echo "$(date -u +%FT%TZ) $*" | tee "$RUN/STATE"; }

stop_pod(){  # stop (not terminate): the /workspace volume with checkpoints and results is kept
  stage "STOPPING pod ($1)"
  if [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ]; then
    # The pod-scoped key may only stop its own pod; the GraphQL podStop mutation is what it is allowed to call.
    curl -s https://api.runpod.io/graphql -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" \
      -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id desiredStatus } }\"}" || true
  else
    echo "no RUNPOD_API_KEY in the pod env: cannot self-stop"
  fi
}
# Hard safety cap: whatever happens, stop the pod after MAX_HOURS.
( sleep $((MAX_HOURS * 3600)); stop_pod "watchdog: ${MAX_HOURS}h cap reached" ) &
trap 'stop_pod "pipeline exited (status $?)"' EXIT

stage "SETUP"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DEBIAN_FRONTEND=noninteractive MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=4
apt-get update -qq && apt-get install -y -qq --no-install-recommends git git-lfs curl ca-certificates build-essential \
  cmake python3-dev python3-venv ffmpeg libegl1 libgl1 libgles2 libglvnd0 libglx0 libegl1-mesa-dev libosmesa6 \
  libglib2.0-0 libsm6 libxext6 libxrender1 > /tmp/apt.log 2>&1 || { tail -20 /tmp/apt.log; exit 1; }
mkdir -p /usr/share/glvnd/egl_vendor.d
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo '{ "file_format_version" : "1.0.0", "ICD" : { "library_path" : "libEGL_nvidia.so.0" } }' \
  > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
command -v uv >/dev/null || { python3 -m venv /opt/uvv && /opt/uvv/bin/pip -q install uv && ln -sf /opt/uvv/bin/uv /usr/local/bin/uv; }
[ -d "$REPO" ] || git clone -q https://github.com/mkchoithani/robotics-model.git "$REPO"
git -C "$REPO" pull -q || true
if [ ! -x /opt/meson/bin/python ]; then
  uv venv -q --python 3.12 /opt/meson
  uv pip install -q --python /opt/meson/bin/python torch --index-url https://download.pytorch.org/whl/cu124
  uv pip install -q --python /opt/meson/bin/python -e "$REPO[libero]"
fi
PY=/opt/meson/bin/python
$PY -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name())" || exit 1

stage "DOWNLOAD LIBERO"
if [ ! -f "$DATA/.complete" ]; then
  $PY -c "from meson01.data.libero import download_libero; download_libero('$DATA')" && touch "$DATA/.complete" || exit 1
fi

stage "TRAIN (target $STEPS steps)"
if [ ! -f "$RUN/last.pt" ]; then
  $PY "$REPO/scripts/train_libero.py" --data "$DATA" --out "$RUN" --steps "$STEPS" --batch-size "$BATCH" \
    --workers "$WORKERS" --save-every 2500 || exit 1
  # keep only the two newest step checkpoints (each holds optimizer state)
  ls -1 "$RUN"/step_*.pt 2>/dev/null | sort -t_ -k2 -n | head -n -2 | xargs -r rm -f
fi

stage "SIM SETUP (openpi LIBERO client @ $OPENPI_PIN)"
if [ ! -x "$OPENPI/examples/libero/.venv/bin/python" ]; then
  [ -d "$OPENPI" ] || git clone -q --recurse-submodules https://github.com/Physical-Intelligence/openpi.git "$OPENPI"
  git -C "$OPENPI" checkout -q "$OPENPI_PIN" && git -C "$OPENPI" submodule update -q --init --recursive
  ( cd "$OPENPI" && uv venv -q --python 3.8 examples/libero/.venv && source examples/libero/.venv/bin/activate &&
    uv pip install -q -r examples/libero/requirements.txt -r third_party/libero/requirements.txt \
      --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match &&
    uv pip install -q -e packages/openpi-client -e third_party/libero ) || exit 1
  mkdir -p /root/.libero; L=$OPENPI/third_party/libero/libero/libero
  printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n' \
    "$L" "$L" "$L" "$L" "$L" > /root/.libero/config.yaml
fi

stage "EVAL ($TRIALS trials/task: $SUITES)"
$PY "$REPO/scripts/serve_libero.py" --run "$RUN" --port 8000 > "$RUN/server.log" 2>&1 &
SERVER=$!
for _ in $(seq 120); do (echo > /dev/tcp/127.0.0.1/8000) 2>/dev/null && break; sleep 2; done
# MuJoCo rendering: software (OSMesa) by default. GPU EGL rendering hung on env.reset on H100 hosts.
# The suites run in parallel (one simulator process each; the policy server batches nothing, it just serves).
EVAL_GL=${EVAL_GL:-osmesa}
PIDS=""
for SUITE in $SUITES; do
  OUT=$RUN/eval/$SUITE; [ -f "$OUT/done" ] && continue; rm -rf "$OUT"; mkdir -p "$OUT/videos"
  ( cd "$OPENPI" && source examples/libero/.venv/bin/activate && export PYTHONPATH=$OPENPI/third_party/libero \
      MUJOCO_GL=$EVAL_GL PYOPENGL_PLATFORM=$EVAL_GL &&
    python examples/libero/main.py --args.task-suite-name "$SUITE" --args.num-trials-per-task "$TRIALS" \
      --args.video-out-path "$OUT/videos" > "$OUT/eval.log" 2>&1; echo "exit=$?" >> "$OUT/eval.log"
    grep -q "Total success rate" "$OUT/eval.log" && touch "$OUT/done" ) &
  PIDS="$PIDS $!"
done
for P in $PIDS; do wait "$P"; done
for SUITE in $SUITES; do echo "$SUITE: $(grep -a 'Total success rate' "$RUN/eval/$SUITE/eval.log" | tail -1)"; done
kill $SERVER 2>/dev/null

stage "RESULTS"
$PY - "$RUN" <<'PY'
import json, pathlib, re, sys
run = pathlib.Path(sys.argv[1]); rows, res = [], {}
for d in sorted((run / "eval").glob("*")):
    log = (d / "eval.log").read_text() if (d / "eval.log").exists() else ""
    tot = re.findall(r"Total success rate: ([0-9.]+)", log); eps = re.findall(r"Total episodes: (\d+)", log)
    res[d.name] = {"success_rate": float(tot[-1]) if tot else None, "episodes": int(eps[-1]) if eps else 0}
    rows.append(f"| {d.name} | {res[d.name]['success_rate']*100:.1f}% | {res[d.name]['episodes']} |" if tot else f"| {d.name} | incomplete | |")
logs = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines() if l.strip()]
res["train"] = {"steps": logs[-1]["step"] + 1, "first_loss": logs[0]["loss"], "last_loss": logs[-1]["loss"]} if logs else {}
(run / "results.json").write_text(json.dumps(res, indent=1))
md = ["# meson0.1 (small, from scratch) on LIBERO", "", "| suite | success | episodes |", "|---|---|---|", *rows, "",
      f"Training: {res['train']}"]
(run / "results.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
PY
stage "DONE"

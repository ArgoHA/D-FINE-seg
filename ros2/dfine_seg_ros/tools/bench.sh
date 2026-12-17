#!/bin/bash
# Runs the node for warmup + FRAMES frames with a subscriber in another process (latency_probe),
# then prints the node's timing summary and what the subscriber saw. One run at a time: only
# one process may hold the camera.
#   bench.sh PARAMS_YAML [FRAMES] [TOPIC] [node args...]
#   bench.sh my.yaml 300 /dfine_seg/sem_seg
#   bench.sh my.yaml 300 /dfine_seg/detections -p file:=frame.yuyv -p period_ms:=0.0
# Logs go to $OUT (default /tmp/dfine_seg_bench). DDS=<FASTDDS_BUILTIN_TRANSPORTS value> applies
# to the node and the probe alike (mixed settings may not talk to each other).
PARAMS=${1:?usage: bench.sh PARAMS_YAML [FRAMES] [TOPIC] [node args...]}
FRAMES=${2:-300}
TOPIC=${3:-/dfine_seg/sem_seg}
shift $(( $# < 3 ? $# : 3 ))
OUT=${OUT:-/tmp/dfine_seg_bench}
mkdir -p "$OUT"
[ -n "${DDS:-}" ] && export FASTDDS_BUILTIN_TRANSPORTS=$DDS
PREFIX=$(ros2 pkg prefix dfine_seg_ros) || { echo "source your workspace first"; exit 1; }
NODE=$PREFIX/lib/dfine_seg_ros/dfine_seg_node  # the binaries, not `ros2 run` (its wrapper
PROBE=$PREFIX/lib/dfine_seg_ros/latency_probe  # process does not pass kill on to the child)
TYPE=image
[[ $TOPIC == */detections ]] && TYPE=detections
if pgrep -x dfine_seg_node > /dev/null; then echo "a dfine_seg_node is already running: stop it first"; exit 1; fi

strip() { sed 's/^\[[^]]*\] \[[^]]*\] \[[^]]*\]: //'; }
"$PROBE" --ros-args -p topic:=$TOPIC -p type:=$TYPE -p count:=$FRAMES > "$OUT/probe.txt" 2>&1 &
pid=$!
sleep 1
ok=1
"$NODE" --ros-args --params-file "$PARAMS" -p bench_frames:=$FRAMES "$@" > "$OUT/node.txt" 2>&1 \
  || { echo "node FAILED ($?): $OUT/node.txt"; ok=0; }
sleep 0.5
kill -INT $pid 2>/dev/null; wait $pid 2>/dev/null  # the probe reports what it got (every_n, drops)
grep -E "bench:|median" "$OUT/node.txt" | strip
grep -E "msgs" "$OUT/probe.txt" | strip | sed "s|^|  subscriber ($TOPIC): |"
# exit status 1 unless the node finished its run and the subscriber got messages
[ $ok = 1 ] && ! grep -q "bench:" "$OUT/node.txt" && { echo "no summary from the node: $OUT/node.txt"; ok=0; }
grep -q " msgs " "$OUT/probe.txt" || { echo "the subscriber got no messages: $OUT/probe.txt"; ok=0; }
[ $ok = 1 ]

# Full-scale DEP8 decode (two-node stage, 12-10): CUDA-graph sizes for max-num-seqs XF_D_MNS (512) requests per rank.
# A decode step with DSpark k draft tokens has (1 + k) rows per request (k = 2 -> 3), so every captured size is a multiple of
# (1 + k). AMD's list (#5383) captures every multiple of (1 + k) up to max-num-seqs x (1 + k): at 512 requests that is 512
# graphs (capture time and graph memory). Here: every multiple of (1 + k) up to XF_GRAPH_FINE_MAX rows (96 = 32 requests),
# then every XF_GRAPH_STEP rows (24 = 8 requests; must be a multiple of 1 + k) up to the maximum -> 92 sizes at k = 2; a
# padded step wastes at most 23 rows (< 2% at the ~1,200 rows of a full-load step).
# Sourced at the end of a DEP8 arm: replaces the --compilation-config / --max-cudagraph-capture-size values in D_ARGS_X.
_rows=$(( 1 + ${SPEC_K:-5} ))
_gmax=$(( ${XF_D_MNS:-512} * _rows ))
# 12-10: XF_GRAPH_MAX caps the largest captured size (rows; rounded down to a multiple of 1 + k). Larger steps run eager.
[[ -n ${XF_GRAPH_MAX:-} ]] && (( XF_GRAPH_MAX < _gmax )) && _gmax=$(( XF_GRAPH_MAX / _rows * _rows ))
_fine=${XF_GRAPH_FINE_MAX:-96}
_step=${XF_GRAPH_STEP:-24}
(( _step % _rows == 0 )) || { echo "_full_d8_graphs.inc: XF_GRAPH_STEP $_step is not a multiple of 1 + k = $_rows" >&2; exit 1; }
_gl=""; _s=$_rows; _last=0
while (( _s <= _gmax )); do
    _gl+="${_gl:+,}$_s"; _last=$_s
    if (( _s < _fine )); then _s=$(( _s + _rows )); else _s=$(( _s + _step )); fi
done
(( _last == _gmax )) || _gl+=",$_gmax"
_a=()
for (( _i = 0; _i < ${#D_ARGS_X[@]}; _i++ )); do
    case ${D_ARGS_X[$_i]} in
        --compilation-config) _a+=(--compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$_gl]}"); _i=$(( _i + 1 )) ;;
        --max-cudagraph-capture-size) _a+=(--max-cudagraph-capture-size "$_gmax"); _i=$(( _i + 1 )) ;;
        *) _a+=("${D_ARGS_X[$_i]}") ;;
    esac
done
D_ARGS_X=("${_a[@]}")

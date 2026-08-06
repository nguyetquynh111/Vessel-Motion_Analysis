#!/usr/bin/env bash

set -euo pipefail

usage() {
  echo "Usage: $0 LCA_VIDEO RCA_VIDEO OUTPUT_DIR"
  exit 1
}

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

fail() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

require_file() {
  local path="$1"
  [ -f "$path" ] || fail "Required file not found: $path"
}

require_dir() {
  local path="$1"
  [ -d "$path" ] || fail "Required directory not found: $path"
}

to_abs_path() {
  local path="$1"

  case "$path" in
    /*) printf '%s\n' "$path" ;;
    *) printf '%s/%s\n' "$(pwd)" "$path" ;;
  esac
}

get_metric() {
  local csv_path="$1"
  local metric_name="$2"
  local value

  value="$(get_metric_raw "$csv_path" "$metric_name")" || fail "Metric '$metric_name' not found in $csv_path"

  [ -n "$value" ] || fail "Metric '$metric_name' is empty in $csv_path"

  if ! is_finite_number "$value"; then
    fail "Metric '$metric_name' is not numeric in $csv_path: $value"
  fi

  printf '%s\n' "$value"
}

get_metric_raw() {
  local csv_path="$1"
  local metric_name="$2"

  awk -F',' -v target="$metric_name" '
    BEGIN {
      found = 0
    }
    NR == 1 {
      next
    }
    {
      key = $1
      val = $2
      gsub(/\r/, "", key)
      gsub(/\r/, "", val)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", key)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", val)
      if (key != target) {
        next
      }
      print val
      found = 1
      exit
    }
    END {
      if (!found) {
        exit 1
      }
    }
  ' "$csv_path"
}

get_optional_metric() {
  local csv_path="$1"
  local metric_name="$2"
  local value

  if ! value="$(get_metric_raw "$csv_path" "$metric_name" 2>/dev/null)"; then
    printf '\n'
    return 0
  fi

  if [ -z "$value" ]; then
    printf '\n'
    return 0
  fi

  if ! is_finite_number "$value"; then
    printf '\n'
    return 0
  fi

  printf '%s\n' "$value"
}

is_finite_number() {
  local value="$1"

  awk -v value="$value" '
    BEGIN {
      if (value ~ /^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/) {
        exit 0
      }
      exit 1
    }
  '
}

percent_difference() {
  local left="$1"
  local right="$2"

  awk -v a="$left" -v b="$right" '
    BEGIN {
      diff = a - b
      if (diff < 0) {
        diff = -diff
      }

      base = (a + b) / 2.0

      if (base == 0) {
        print "0"
      } else {
        printf "%.6f\n", (diff / base) * 100
      }
    }
  '
}

is_greater_than() {
  local value="$1"
  local threshold="$2"

  awk -v value="$value" -v threshold="$threshold" 'BEGIN { exit (value > threshold ? 0 : 1) }'
}

format_seconds_or_na() {
  local value="$1"

  if [ -n "$value" ]; then
    printf '%s sec\n' "$value"
  else
    printf 'N/A\n'
  fi
}

motion_comparison_observation() {
  local lca_motion_mean="$1"
  local rca_motion_mean="$2"
  local diff_percent="$3"

  if is_greater_than "$diff_percent" "10"; then
    if is_greater_than "$rca_motion_mean" "$lca_motion_mean"; then
      printf 'RCA shows higher motion magnitude than LCA (~%s%% difference)\n' "$diff_percent"
    else
      printf 'LCA shows higher motion magnitude than RCA (~%s%% difference)\n' "$diff_percent"
    fi
  else
    printf 'Motion magnitude between LCA and RCA is comparable\n'
  fi
}

motion_asymmetry_observation() {
  local diff_percent="$1"

  if is_greater_than "$diff_percent" "15"; then
    printf 'Asymmetric motion pattern observed between vessels\n'
  else
    printf 'Motion pattern appears relatively symmetric\n'
  fi
}

directional_behavior_observation() {
  local lca_directional_consistency="$1"
  local rca_directional_consistency="$2"

  if is_greater_than "$lca_directional_consistency" "$rca_directional_consistency"; then
    printf 'LCA exhibits more consistent directional motion\n'
  else
    printf 'RCA exhibits more consistent directional motion\n'
  fi
}

temporal_pattern_observation() {
  local lca_temporal_smoothness="$1"
  local rca_temporal_smoothness="$2"

  if is_greater_than "0.7" "$lca_temporal_smoothness" || is_greater_than "0.7" "$rca_temporal_smoothness"; then
    printf 'Motion signal shows temporal variability\n'
  else
    printf 'Motion signal appears temporally smooth\n'
  fi
}

periodicity_observation() {
  local lca_peak_interval="$1"
  local lca_autocorr_periodicity="$2"
  local rca_peak_interval="$3"
  local rca_autocorr_periodicity="$4"
  local lca_periodicity_diff_percent="$5"
  local rca_periodicity_diff_percent="$6"

  if [ -z "$lca_peak_interval" ] || [ -z "$lca_autocorr_periodicity" ] || [ -z "$rca_peak_interval" ] || [ -z "$rca_autocorr_periodicity" ]; then
    printf 'Cardiac motion periodicity appears less regular\n'
    return 0
  fi

  if is_greater_than "$lca_periodicity_diff_percent" "20" || is_greater_than "$rca_periodicity_diff_percent" "20"; then
    printf 'Cardiac motion periodicity appears less regular\n'
  else
    printf 'Cardiac motion shows identifiable periodic pattern\n'
  fi
}

if [ "$#" -ne 3 ]; then
  usage
fi

LCA_VIDEO="$(to_abs_path "$1")"
RCA_VIDEO="$(to_abs_path "$2")"
OUTPUT_DIR="$(to_abs_path "$3")"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_SCRIPT="$SCRIPT_DIR/run_pipeline.sh"
TEMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/dual_pipeline.XXXXXX")"

require_file "$PIPELINE_SCRIPT"
require_file "$LCA_VIDEO"
require_file "$RCA_VIDEO"

mkdir -p "$OUTPUT_DIR"
require_dir "$OUTPUT_DIR"

LCA_OUTPUT_DIR="$OUTPUT_DIR/LCA"
RCA_OUTPUT_DIR="$OUTPUT_DIR/RCA"
LCA_TEMP_OUTPUT_DIR="$TEMP_ROOT/LCA"
RCA_TEMP_OUTPUT_DIR="$TEMP_ROOT/RCA"

cleanup() {
  rm -rf "$TEMP_ROOT"
}

trap cleanup EXIT

stage_output_dir() {
  local source_dir="$1"
  local destination_dir="$2"

  [ -d "$source_dir" ] || fail "Missing completed output directory: $source_dir"
  rm -rf "$destination_dir"
  mv "$source_dir" "$destination_dir"
}

log "Starting dual coronary motion pipeline"
log "LCA video: $LCA_VIDEO"
log "RCA video: $RCA_VIDEO"
log "Output directory: $OUTPUT_DIR"

log "Running LCA pipeline"
bash "$PIPELINE_SCRIPT" "$LCA_VIDEO" "$LCA_TEMP_OUTPUT_DIR"
require_file "$LCA_TEMP_OUTPUT_DIR/metrics_summary.csv"
stage_output_dir "$LCA_TEMP_OUTPUT_DIR" "$LCA_OUTPUT_DIR"

log "Running RCA pipeline"
bash "$PIPELINE_SCRIPT" "$RCA_VIDEO" "$RCA_TEMP_OUTPUT_DIR"
require_file "$RCA_TEMP_OUTPUT_DIR/metrics_summary.csv"
stage_output_dir "$RCA_TEMP_OUTPUT_DIR" "$RCA_OUTPUT_DIR"

LCA_METRICS="$LCA_OUTPUT_DIR/metrics_summary.csv"
RCA_METRICS="$RCA_OUTPUT_DIR/metrics_summary.csv"

require_file "$LCA_METRICS"
require_file "$RCA_METRICS"

log "Reading LCA metrics from $LCA_METRICS"
LCA_MOTION_MEAN="$(get_metric "$LCA_METRICS" "motion_mean")"
LCA_TEMPORAL_AMPLITUDE="$(get_metric "$LCA_METRICS" "temporal_amplitude")"
LCA_DIRECTIONAL_CONSISTENCY="$(get_metric "$LCA_METRICS" "directional_consistency_mean")"
LCA_TEMPORAL_SMOOTHNESS="$(get_metric "$LCA_METRICS" "temporal_smoothness")"
LCA_PEAK_INTERVAL="$(get_optional_metric "$LCA_METRICS" "inter_peak_interval_mean_sec")"
LCA_AUTOCORR_PERIODICITY="$(get_optional_metric "$LCA_METRICS" "autocorrelation_periodicity_sec")"

log "Reading RCA metrics from $RCA_METRICS"
RCA_MOTION_MEAN="$(get_metric "$RCA_METRICS" "motion_mean")"
RCA_TEMPORAL_AMPLITUDE="$(get_metric "$RCA_METRICS" "temporal_amplitude")"
RCA_DIRECTIONAL_CONSISTENCY="$(get_metric "$RCA_METRICS" "directional_consistency_mean")"
RCA_TEMPORAL_SMOOTHNESS="$(get_metric "$RCA_METRICS" "temporal_smoothness")"
RCA_PEAK_INTERVAL="$(get_optional_metric "$RCA_METRICS" "inter_peak_interval_mean_sec")"
RCA_AUTOCORR_PERIODICITY="$(get_optional_metric "$RCA_METRICS" "autocorrelation_periodicity_sec")"

MOTION_DIFF_PERCENT="$(percent_difference "$LCA_MOTION_MEAN" "$RCA_MOTION_MEAN")"
LCA_PERIODICITY_DIFF_PERCENT=""
RCA_PERIODICITY_DIFF_PERCENT=""
if [ -n "$LCA_PEAK_INTERVAL" ] && [ -n "$LCA_AUTOCORR_PERIODICITY" ]; then
  LCA_PERIODICITY_DIFF_PERCENT="$(percent_difference "$LCA_PEAK_INTERVAL" "$LCA_AUTOCORR_PERIODICITY")"
fi
if [ -n "$RCA_PEAK_INTERVAL" ] && [ -n "$RCA_AUTOCORR_PERIODICITY" ]; then
  RCA_PERIODICITY_DIFF_PERCENT="$(percent_difference "$RCA_PEAK_INTERVAL" "$RCA_AUTOCORR_PERIODICITY")"
fi

MOTION_COMPARISON_TEXT="$(motion_comparison_observation "$LCA_MOTION_MEAN" "$RCA_MOTION_MEAN" "$MOTION_DIFF_PERCENT")"
MOTION_ASYMMETRY_TEXT="$(motion_asymmetry_observation "$MOTION_DIFF_PERCENT")"
DIRECTIONAL_BEHAVIOR_TEXT="$(directional_behavior_observation "$LCA_DIRECTIONAL_CONSISTENCY" "$RCA_DIRECTIONAL_CONSISTENCY")"
TEMPORAL_PATTERN_TEXT="$(temporal_pattern_observation "$LCA_TEMPORAL_SMOOTHNESS" "$RCA_TEMPORAL_SMOOTHNESS")"
PERIODICITY_TEXT="$(periodicity_observation "$LCA_PEAK_INTERVAL" "$LCA_AUTOCORR_PERIODICITY" "$RCA_PEAK_INTERVAL" "$RCA_AUTOCORR_PERIODICITY" "$LCA_PERIODICITY_DIFF_PERCENT" "$RCA_PERIODICITY_DIFF_PERCENT")"

LCA_PEAK_INTERVAL_TEXT="$(format_seconds_or_na "$LCA_PEAK_INTERVAL")"
RCA_PEAK_INTERVAL_TEXT="$(format_seconds_or_na "$RCA_PEAK_INTERVAL")"
LCA_AUTOCORR_PERIODICITY_TEXT="$(format_seconds_or_na "$LCA_AUTOCORR_PERIODICITY")"
RCA_AUTOCORR_PERIODICITY_TEXT="$(format_seconds_or_na "$RCA_AUTOCORR_PERIODICITY")"

SUMMARY_FILE="$OUTPUT_DIR/motion_summary.txt"

log "Writing motion summary to $SUMMARY_FILE"
cat > "$SUMMARY_FILE" <<EOF
Patient-level motion analysis (quantitative comparison):

- Motion magnitude:
  LCA: $LCA_MOTION_MEAN
  RCA: $RCA_MOTION_MEAN
  Relative difference: ${MOTION_DIFF_PERCENT} %

- Temporal amplitude:
  LCA: $LCA_TEMPORAL_AMPLITUDE
  RCA: $RCA_TEMPORAL_AMPLITUDE

- Directional consistency:
  LCA: $LCA_DIRECTIONAL_CONSISTENCY
  RCA: $RCA_DIRECTIONAL_CONSISTENCY

- Peak interval:
  LCA: $LCA_PEAK_INTERVAL_TEXT
  RCA: $RCA_PEAK_INTERVAL_TEXT

- Autocorrelation periodicity:
  LCA: $LCA_AUTOCORR_PERIODICITY_TEXT
  RCA: $RCA_AUTOCORR_PERIODICITY_TEXT

- Temporal smoothness:
  LCA: $LCA_TEMPORAL_SMOOTHNESS
  RCA: $RCA_TEMPORAL_SMOOTHNESS

Key Observations:
- $MOTION_COMPARISON_TEXT
- $MOTION_ASYMMETRY_TEXT
- $DIRECTIONAL_BEHAVIOR_TEXT
- $TEMPORAL_PATTERN_TEXT
- $PERIODICITY_TEXT

Note: This is a quantitative motion analysis derived from angiography. No clinical diagnosis is made.
EOF

log "Motion summary generated"
cat "$SUMMARY_FILE"

# Kimi-K3 ReplaySSM and state-pool capacity bundle

Recorded historical evidence; no additional experiments were run during publication.

## Result

r1 logical KV 2,307,568, MRR 46; r2 logical KV 5,471,144 (2.37×), MRR 64, 21 GB device free. r2 full native GSM8K .9651/.9644 and coding real AL 3.20/3.07 versus r1 3.11/3.02, native GSM8K window AL 4.68.

[Structured result](items/result/summary.json)

## Environment

Same Kimi-K3 TP8/DCP8 DSpark block 7 on MI355X. r2 bundle enables linear ReplaySSM, caps mamba state pool at 320 and requests MRR 64; Rust TreeCore on all 8 ranks and local weight loading used in this configuration.

## Reproduce

Verify actual KDA state/SSM intermediate allocations. Use the documented --enable-linear-replayssm-spec plus --max-mamba-cache-size 320 and MRR 64 configuration; preserve the tested DSpark draft/attention and TreeCore support. Run full native GSM8K and coding acceptance, record logical KV and state-pool sizes; compare effective live capacity under the intended workload.

## Limitations

Verified combined capacity and native-output gate, not an isolated ReplaySSM speedup. Real C44 score 1542→1610.8 used different nodes and is within node spread. The intermediate state, cap and TreeCore changes were bundled, so individual effects are not isolated.

## Evidence

- [replayssm-capacity-native-gate.txt](items/result/source/replayssm-capacity-native-gate.txt)
- [state-pool-procedure.txt](items/result/source/state-pool-procedure.txt)
- [dummy_probe.sh.txt](items/code/dummy_probe.sh.txt)
- [accept_probe.py.txt](items/code/accept_probe.py.txt)

[Source manifest](../SOURCE.json)

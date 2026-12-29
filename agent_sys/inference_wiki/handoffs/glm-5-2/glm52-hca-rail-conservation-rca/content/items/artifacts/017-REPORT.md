95: - The router recorded 2788 P/D selections in total: 1350 cross-NUMA, 1438 same-NUMA;
96: - The 56 business failures that can be reconciled via the bootstrap room on both the Prefill and the Decode side are all cross-rank
97:   and cross-NUMA;
98: - cross-NUMA failures are 56/1350, i.e. 4.148%;
99: - same-NUMA failures are 0/1438;
100: - The failures cover 15 rank pairs: P0→D7(2), P1→D4(3), P1→D6(7),
101:   P1→D7(6), P2→D6(2), P3→D4(1), P3→D5(5), P3→D6(3),
102:   P4→D1(3), P5→D2(9), P5→D3(3), P6→D1(4), P6→D2(2),
103:   P7→D1(3), P7→D3(3).
192: | case | rail | Receive buffer | Send buffer | Gb/s per rail | node-001 nic_rx_loss per rail | node-001 PFC pause_tx | node-002 ack_timeout |
193: |---|---|---|---|---|---|---|---|
194: | a1/a2 | 8 | local | local | 385.8–389.7 | ≤5k (noise) | 0 | 0 |
195: | b1 | 8 | cross-NUMA | local | 197–221 | 13.2M–22.7M | 6.60M | 21063 |
196: | c1 | ionic_0 only | cross-NUMA | local | 389.7 | 192 | 0 | 0 |
197: | d1 | the 4 on NUMA0 | cross-NUMA | local | 208–220 | 18.3M–21.8M | 3.24M | 10128 |
198: | e1 | 8 | local | cross-NUMA | 121–312 | 0–64k, oos 0 | 0 | 15 |
199: | e2 | the 4 on NUMA0 | local | cross-NUMA | 245–377 | 0 | 0 | 0 |
200: 
201: Single-rail (ionic_0) detail for b1: node-002 sent 229,090,159 frames, and node-001's MAC received all of them;
202: the RDMA engine accepted only 206,417,184 (22,672,975 dropped, 9.9%); node-001 sent 1.62M seq NAKs and
203: 976,810 priority-3 PFC pauses (1.16 seconds paused in total), yet packets were still dropped; node-002 retransmitted
204: 100,971,720 packets (44% of those sent), of which 76.7M were judged duplicate by the receiver;
205: `rx_rdma_ecn_pkts` and CNP are both 0.
206: 
207: Conclusions:
208: 
209: - A single rail writing cross-NUMA runs at full line rate and cleanly (c1), so it is not that "cross-NUMA is unusable";
210: - When multiple rails write data into memory on the receiver's other socket at the same time, the receiving NIC drops packets internally;
211:   PFC is sent but does not prevent the drops, and ECN/DCQCN does not take part; go-back-N retransmissions and
212:   ACK timeouts surge as a result, and bandwidth halves;
213: - Cross-NUMA reads on the sender (e1/e2) only slow the sender down; the receiver has no sequence errors;
214:   e1 still has 15 ACK timeouts, to be rechecked in the GPU-memory experiment.
215: 
216: Additional items excluded on 2026-10-06 (`matrix/hostmem-tclass-ab-node-022-node-026-20261006T1047Z/`,
217: `matrix/hostmem-pcie-ro-ab-node-022-node-026-20261006T1051Z/`, same shape as b1):
218: 
219: - The four runs with GRH traffic class default, 0, 104 (DSCP 26), 106 (DSCP 26 + ECT0)
220:   gave identical results: in each run node-001 dropped 149–167 million packets, PFC pause 5.9–10.8M, node-002 ACK timeout
221:   18.6k–21.1k; under ECT0 `rx_rdma_ecn_pkts` is still 0. So it is not a problem of RoCE traffic landing in
222:   a non-lossless priority, of the kind software could fix by changing the TC, and the switch does no ECN marking either;
223: - Under `ib_write_bw --disable_pcie_relaxed` the receiver-side cross-NUMA drops are the same (161 million);
224:   whether PCIe relaxed ordering is requested makes no difference;
324: - Total bandwidth: during v1's C80 profiling, node-001 inbound averaged about 16 GB/s and still dropped packets, while a same-NUMA
325:   1:1 permutation at 270 GB/s was clean; the deciding factor is the number of inbound NICs per GPU.
461: | Image and policy | offset | GB/s per pair | GB/s per D GPU | node-001 drops | node-001 OOS | node-001 PFC pause_tx | node-002 retransmitted packets | node-002 ACK timeout |
462: |---|---|---|---|---|---|---|---|---|
463: | v2 auto (4 NICs within the destination NUMA) | 0 | 12.3–13.5 | 51 | 280,401,207 | 20,375,043 | 60,769,560 | 1,326,269,151 | 34,509 |
464: | v2 auto | 4 | 13.3–14.0 | 55 | 100,465,714 | 7,974,739 | 70,304,420 | 394,492,405 | 16,774 |
465: | v2 destination-local (only `ionic_j`) | 0 | 9.3–11.2 | 41 | 0 | 0 | 0 | 0 | 0 |
466: | v2 destination-local | 4 | 8.0–8.5 | 33 | 0 | 0 | 0 | 0 | 0 |
467: | v3 auto (pinned rail) | 0 | 9.2–11.3 | 41 | 0 | 0 | 0 | 0 | 0 |
468: | v3 auto | 4 | 7.9–8.7 | 33 | 0 | 0 | 0 | 0 | 0 |
469: 
470: - When 4 NICs write to the same GPU, inbound is limited by that GPU's PCIe link to 51–55 GB/s, and the NICs
471:   drop many packets; with offset 0 all writes are on the local socket, which shows that condition B alone is enough to trigger it;
472: - These two waves still have more than ten thousand ACK timeouts under the 1.07 s timeout, which are tail
473:   timeouts following real packet loss, not spurious timeouts;
474: - When each GPU receives only through its own NIC it is completely clean, and inbound is one NIC's line rate (local-socket
475:   read about 41 GB/s, cross-socket read about 33 GB/s); with offset 4, the sender's cross-socket reads under
476:   the 1.07 s timeout have no ACK timeouts;
477: - v3's production policy auto (shared 8-HCA) gives the same result as using only `ionic_j`, which proves that the pinned
478:   rail code path works as intended.
480: #### v3's C80 and 64-pair qualification matrix
481: 
482: Run: `runs/fix-02-node-022-node-026-20261006T1337Z/` (13:37–14:24 UTC, v3 image
483: `88286215b79d`; the live config proves the images on both ends, `MC_ENABLE_DEST_LOCAL_RAIL=1`,
484: `MC_IB_TIMEOUT=18`, affinity off, shared 8-HCA); qualification matrix
485: `matrix/cert-v3-node-022-node-026-20261006/` (8 permutation waves, 60 seconds per wave, covering 64 pairs).
486: `certify_results.py` passes 21 of its 22 gates (`analysis/certification.json`):
487: 
488: - Matrix: all 64 pairs byte-verify; CQE12, retry exhausted,
489:   `req_tx_retry_excd_err`, `tx_rdma_ack_timeout` are all 0, and drops, OOS, PFC are also 0;
490: - AgentX: all 164 warmup and 2608 profiling requests succeeded; transfer failure,
491:   CQE12, retry exhausted, session failed, `session not alive` are all 0; the 8
492:   Decode ranks have 347–348 requests each;
493: - Not passed: node-002 `tx_rdma_ack_timeout` 20.
621: | `repro-02` | base `fd7220a5` | 2478 | 54 | 51 | 256,452 | 10.62 / 4.88 | 12.02 / 21.16 | — |
622: | `fix-01` | v1 | 2592 | 2 (warmup empty responses) | 0 | 268,402 | 9.77 / 5.00 | 12.19 / 20.75 | 1245 |
623: | `fix-02` | **v3 (final)** | 2608 | 0 | 0 | 270,759 | 10.09 / 4.79 | 12.58 / 20.21 | 20 |
624: | `fix-03` | v4 | 2556 | 0 | 0 | 264,555 | 9.74 / 4.52 | 12.68 / 20.45 | 18 |
625: 
626: - **Functionality:** after the fix, transfer failures drop from 51 to 0. v3's throughput is 5.6% higher than the base, and the TTFT
627:   mean is 5% lower.
628: - **Cost:** the ITL mean is about 5% higher (12.02 → 12.58 ms), while p95 is actually lower. Each Decode GPU receives through only
629:   one NIC; the inbound cap is about 41 GB/s with local-socket reads and about 33 GB/s with cross-socket reads (section 3.7
630:   fan-in matrix). The actual KV rate at C80 is far below this cap: in the node-004→node-001 run, the whole Prefill
631:   node's send rate averaged only 62 Gb/s.

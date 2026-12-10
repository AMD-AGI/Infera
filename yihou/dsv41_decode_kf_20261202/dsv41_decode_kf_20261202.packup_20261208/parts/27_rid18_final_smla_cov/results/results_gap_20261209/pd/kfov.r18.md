# Forge overlay hit counters per arm (kfov_hits.py; Python-side shim counters)

## on run 1: /n/s16-gn18-2p1d4-stickyp2-mr1024-m085d084

processes with hits: 0 ()

no hits (no kfov dir, or the overlay never counted)

## on run 2: /n/s16-gn18b-2p1d4-stickyp2-mr1024-m085d084

processes with hits: 0 ()

no hits (no kfov dir, or the overlay never counted)

## ovl2 run 1: /n/s16-k218-2p1d4-stickyp2-mr1024-m085d084

processes with hits: 8 (kfov_state_30027.json, kfov_state_30595.json, kfov_state_30596.json, kfov_state_30597.json, kfov_state_30598.json, kfov_state_30599.json, kfov_state_43482.json, kfov_state_43483.json)

| key group | hits |
|---|---|
| gemm | 427740 |
| idx | 9792 |
| mhc | 87024 |
| smla | 50804 |
| topk | 48876 |

| key | hits |
|---|---|
| gemm | 427740 |
| topk | 47040 |
| mhc_boundary | 37296 |
| mhc_norm | 37296 |
| mhc_norm_rowxcd | 12432 |
| smla_orig_big_nb2048 | 10032 |
| idx_plain | 6732 |
| idx_page8 | 2448 |
| topk_orig_e128 | 1836 |
| smla_gen_n180 | 912 |
| smla_gen_n192 | 912 |
| smla_gen_n240 | 912 |
| smla_n108 | 912 |
| smla_n12 | 912 |
| smla_n120 | 912 |
| smla_n132 | 912 |
| smla_n144 | 912 |
| smla_n156 | 912 |
| smla_n168 | 912 |
| smla_n18 | 912 |
| smla_n24 | 912 |
| smla_n30 | 912 |
| smla_n36 | 912 |
| smla_n42 | 912 |
| smla_n48 | 912 |
| smla_n6 | 912 |
| smla_n60 | 912 |
| smla_n72 | 912 |
| smla_n84 | 912 |
| smla_n96 | 912 |
| smla_orig_untuned_n1008 | 912 |
| smla_orig_untuned_n264 | 912 |
| smla_orig_untuned_n288 | 912 |
| smla_orig_untuned_n312 | 912 |
| smla_orig_untuned_n336 | 912 |
| smla_orig_untuned_n360 | 912 |
| smla_orig_untuned_n384 | 912 |
| smla_orig_untuned_n432 | 912 |
| smla_orig_untuned_n480 | 912 |
| smla_orig_untuned_n528 | 912 |
| smla_orig_untuned_n576 | 912 |
| smla_orig_untuned_n624 | 912 |
| smla_orig_untuned_n672 | 912 |
| smla_orig_untuned_n720 | 912 |
| smla_orig_untuned_n768 | 912 |
| smla_orig_untuned_n816 | 912 |
| smla_orig_untuned_n864 | 912 |
| smla_orig_untuned_n912 | 912 |
| smla_orig_untuned_n960 | 912 |
| idx_source | 612 |
| smla_orig_swa_only_n120 | 84 |
| smla_orig_swa_only_n1200 | 84 |
| smla_orig_swa_only_n240 | 84 |
| smla_orig_swa_only_n30 | 84 |
| smla_orig_swa_only_n360 | 84 |
| smla_orig_swa_only_n480 | 84 |
| smla_orig_swa_only_n60 | 84 |
| smla_orig_swa_only_n720 | 84 |
| smla_orig_swa_only_n960 | 84 |
| smla_orig_swa_only_n1008 | 48 |

## ovl2 run 2: /n/s16-k218b-2p1d4-stickyp2-mr1024-m085d084

processes with hits: 8 (kfov_state_30027.json, kfov_state_30595.json, kfov_state_30596.json, kfov_state_30597.json, kfov_state_30598.json, kfov_state_30599.json, kfov_state_43480.json, kfov_state_43481.json)

| key group | hits |
|---|---|
| gemm | 434234 |
| idx | 9792 |
| mhc | 87024 |
| smla | 50804 |
| topk | 48876 |

| key | hits |
|---|---|
| gemm | 434234 |
| topk | 47040 |
| mhc_boundary | 37296 |
| mhc_norm | 37296 |
| mhc_norm_rowxcd | 12432 |
| smla_orig_big_nb2048 | 10032 |
| idx_plain | 6732 |
| idx_page8 | 2448 |
| topk_orig_e128 | 1836 |
| smla_gen_n180 | 912 |
| smla_gen_n192 | 912 |
| smla_gen_n240 | 912 |
| smla_n108 | 912 |
| smla_n12 | 912 |
| smla_n120 | 912 |
| smla_n132 | 912 |
| smla_n144 | 912 |
| smla_n156 | 912 |
| smla_n168 | 912 |
| smla_n18 | 912 |
| smla_n24 | 912 |
| smla_n30 | 912 |
| smla_n36 | 912 |
| smla_n42 | 912 |
| smla_n48 | 912 |
| smla_n6 | 912 |
| smla_n60 | 912 |
| smla_n72 | 912 |
| smla_n84 | 912 |
| smla_n96 | 912 |
| smla_orig_untuned_n1008 | 912 |
| smla_orig_untuned_n264 | 912 |
| smla_orig_untuned_n288 | 912 |
| smla_orig_untuned_n312 | 912 |
| smla_orig_untuned_n336 | 912 |
| smla_orig_untuned_n360 | 912 |
| smla_orig_untuned_n384 | 912 |
| smla_orig_untuned_n432 | 912 |
| smla_orig_untuned_n480 | 912 |
| smla_orig_untuned_n528 | 912 |
| smla_orig_untuned_n576 | 912 |
| smla_orig_untuned_n624 | 912 |
| smla_orig_untuned_n672 | 912 |
| smla_orig_untuned_n720 | 912 |
| smla_orig_untuned_n768 | 912 |
| smla_orig_untuned_n816 | 912 |
| smla_orig_untuned_n864 | 912 |
| smla_orig_untuned_n912 | 912 |
| smla_orig_untuned_n960 | 912 |
| idx_source | 612 |
| smla_orig_swa_only_n120 | 84 |
| smla_orig_swa_only_n1200 | 84 |
| smla_orig_swa_only_n240 | 84 |
| smla_orig_swa_only_n30 | 84 |
| smla_orig_swa_only_n360 | 84 |
| smla_orig_swa_only_n480 | 84 |
| smla_orig_swa_only_n60 | 84 |
| smla_orig_swa_only_n720 | 84 |
| smla_orig_swa_only_n960 | 84 |
| smla_orig_swa_only_n1008 | 48 |

## ovl4 run 1: /n/s16-k418-2p1d4-stickyp2-mr1024-m085d084

processes with hits: 8 (kfov_state_30027.json, kfov_state_30595.json, kfov_state_30596.json, kfov_state_30597.json, kfov_state_30598.json, kfov_state_30599.json, kfov_state_43481.json, kfov_state_43482.json)

| key group | hits |
|---|---|
| gemm | 419024 |
| idx | 9792 |
| mhc | 87024 |
| smla | 50804 |
| topk | 48876 |

| key | hits |
|---|---|
| gemm | 419024 |
| topk | 47040 |
| mhc_boundary | 37296 |
| mhc_norm | 37296 |
| mhc_norm_rowxcd | 12432 |
| smla_orig_big_nb2048 | 10032 |
| idx_plain | 6732 |
| idx_page8 | 2448 |
| topk_orig_e128 | 1836 |
| smla_gen_n180 | 912 |
| smla_gen_n192 | 912 |
| smla_gen_n240 | 912 |
| smla_n108 | 912 |
| smla_n12 | 912 |
| smla_n120 | 912 |
| smla_n132 | 912 |
| smla_n144 | 912 |
| smla_n156 | 912 |
| smla_n168 | 912 |
| smla_n18 | 912 |
| smla_n24 | 912 |
| smla_n30 | 912 |
| smla_n36 | 912 |
| smla_n42 | 912 |
| smla_n48 | 912 |
| smla_n6 | 912 |
| smla_n60 | 912 |
| smla_n72 | 912 |
| smla_n84 | 912 |
| smla_n96 | 912 |
| smla_orig_untuned_n1008 | 912 |
| smla_orig_untuned_n264 | 912 |
| smla_orig_untuned_n288 | 912 |
| smla_orig_untuned_n312 | 912 |
| smla_orig_untuned_n336 | 912 |
| smla_orig_untuned_n360 | 912 |
| smla_orig_untuned_n384 | 912 |
| smla_orig_untuned_n432 | 912 |
| smla_orig_untuned_n480 | 912 |
| smla_orig_untuned_n528 | 912 |
| smla_orig_untuned_n576 | 912 |
| smla_orig_untuned_n624 | 912 |
| smla_orig_untuned_n672 | 912 |
| smla_orig_untuned_n720 | 912 |
| smla_orig_untuned_n768 | 912 |
| smla_orig_untuned_n816 | 912 |
| smla_orig_untuned_n864 | 912 |
| smla_orig_untuned_n912 | 912 |
| smla_orig_untuned_n960 | 912 |
| idx_source | 612 |
| smla_orig_swa_only_n120 | 84 |
| smla_orig_swa_only_n1200 | 84 |
| smla_orig_swa_only_n240 | 84 |
| smla_orig_swa_only_n30 | 84 |
| smla_orig_swa_only_n360 | 84 |
| smla_orig_swa_only_n480 | 84 |
| smla_orig_swa_only_n60 | 84 |
| smla_orig_swa_only_n720 | 84 |
| smla_orig_swa_only_n960 | 84 |
| smla_orig_swa_only_n1008 | 48 |

## ovl4 run 2: /n/s16-k418b-2p1d4-stickyp2-mr1024-m085d084

processes with hits: 8 (kfov_state_30027.json, kfov_state_30595.json, kfov_state_30596.json, kfov_state_30597.json, kfov_state_30598.json, kfov_state_30599.json, kfov_state_43483.json, kfov_state_43484.json)

| key group | hits |
|---|---|
| gemm | 418742 |
| idx | 9792 |
| mhc | 87024 |
| smla | 50804 |
| topk | 48876 |

| key | hits |
|---|---|
| gemm | 418742 |
| topk | 47040 |
| mhc_boundary | 37296 |
| mhc_norm | 37296 |
| mhc_norm_rowxcd | 12432 |
| smla_orig_big_nb2048 | 10032 |
| idx_plain | 6732 |
| idx_page8 | 2448 |
| topk_orig_e128 | 1836 |
| smla_gen_n180 | 912 |
| smla_gen_n192 | 912 |
| smla_gen_n240 | 912 |
| smla_n108 | 912 |
| smla_n12 | 912 |
| smla_n120 | 912 |
| smla_n132 | 912 |
| smla_n144 | 912 |
| smla_n156 | 912 |
| smla_n168 | 912 |
| smla_n18 | 912 |
| smla_n24 | 912 |
| smla_n30 | 912 |
| smla_n36 | 912 |
| smla_n42 | 912 |
| smla_n48 | 912 |
| smla_n6 | 912 |
| smla_n60 | 912 |
| smla_n72 | 912 |
| smla_n84 | 912 |
| smla_n96 | 912 |
| smla_orig_untuned_n1008 | 912 |
| smla_orig_untuned_n264 | 912 |
| smla_orig_untuned_n288 | 912 |
| smla_orig_untuned_n312 | 912 |
| smla_orig_untuned_n336 | 912 |
| smla_orig_untuned_n360 | 912 |
| smla_orig_untuned_n384 | 912 |
| smla_orig_untuned_n432 | 912 |
| smla_orig_untuned_n480 | 912 |
| smla_orig_untuned_n528 | 912 |
| smla_orig_untuned_n576 | 912 |
| smla_orig_untuned_n624 | 912 |
| smla_orig_untuned_n672 | 912 |
| smla_orig_untuned_n720 | 912 |
| smla_orig_untuned_n768 | 912 |
| smla_orig_untuned_n816 | 912 |
| smla_orig_untuned_n864 | 912 |
| smla_orig_untuned_n912 | 912 |
| smla_orig_untuned_n960 | 912 |
| idx_source | 612 |
| smla_orig_swa_only_n120 | 84 |
| smla_orig_swa_only_n1200 | 84 |
| smla_orig_swa_only_n240 | 84 |
| smla_orig_swa_only_n30 | 84 |
| smla_orig_swa_only_n360 | 84 |
| smla_orig_swa_only_n480 | 84 |
| smla_orig_swa_only_n60 | 84 |
| smla_orig_swa_only_n720 | 84 |
| smla_orig_swa_only_n960 | 84 |
| smla_orig_swa_only_n1008 | 48 |

## ovl3 run 1: /n/s16-k318-2p1d4-stickyp2-mr1024-m085d084

processes with hits: 8 (kfov_state_30027.json, kfov_state_30595.json, kfov_state_30596.json, kfov_state_30597.json, kfov_state_30598.json, kfov_state_30599.json, kfov_state_43481.json, kfov_state_43482.json)

| key group | hits |
|---|---|
| gemm | 415280 |
| idx | 9792 |
| mhc | 87024 |
| smla | 50804 |
| topk | 48876 |

| key | hits |
|---|---|
| gemm | 415280 |
| topk | 47040 |
| mhc_boundary | 37296 |
| mhc_norm | 37296 |
| mhc_norm_rowxcd | 12432 |
| smla_orig_big_nb2048 | 10032 |
| idx_plain | 6732 |
| idx_page8 | 2448 |
| topk_orig_e128 | 1836 |
| smla_gen_n180 | 912 |
| smla_gen_n192 | 912 |
| smla_gen_n240 | 912 |
| smla_n108 | 912 |
| smla_n12 | 912 |
| smla_n120 | 912 |
| smla_n132 | 912 |
| smla_n144 | 912 |
| smla_n156 | 912 |
| smla_n168 | 912 |
| smla_n18 | 912 |
| smla_n24 | 912 |
| smla_n30 | 912 |
| smla_n36 | 912 |
| smla_n42 | 912 |
| smla_n48 | 912 |
| smla_n6 | 912 |
| smla_n60 | 912 |
| smla_n72 | 912 |
| smla_n84 | 912 |
| smla_n96 | 912 |
| smla_orig_untuned_n1008 | 912 |
| smla_orig_untuned_n264 | 912 |
| smla_orig_untuned_n288 | 912 |
| smla_orig_untuned_n312 | 912 |
| smla_orig_untuned_n336 | 912 |
| smla_orig_untuned_n360 | 912 |
| smla_orig_untuned_n384 | 912 |
| smla_orig_untuned_n432 | 912 |
| smla_orig_untuned_n480 | 912 |
| smla_orig_untuned_n528 | 912 |
| smla_orig_untuned_n576 | 912 |
| smla_orig_untuned_n624 | 912 |
| smla_orig_untuned_n672 | 912 |
| smla_orig_untuned_n720 | 912 |
| smla_orig_untuned_n768 | 912 |
| smla_orig_untuned_n816 | 912 |
| smla_orig_untuned_n864 | 912 |
| smla_orig_untuned_n912 | 912 |
| smla_orig_untuned_n960 | 912 |
| idx_source | 612 |
| smla_orig_swa_only_n120 | 84 |
| smla_orig_swa_only_n1200 | 84 |
| smla_orig_swa_only_n240 | 84 |
| smla_orig_swa_only_n30 | 84 |
| smla_orig_swa_only_n360 | 84 |
| smla_orig_swa_only_n480 | 84 |
| smla_orig_swa_only_n60 | 84 |
| smla_orig_swa_only_n720 | 84 |
| smla_orig_swa_only_n960 | 84 |
| smla_orig_swa_only_n1008 | 48 |

## ovl3 run 2: /n/s16-k318b-2p1d4-stickyp2-mr1024-m085d084

processes with hits: 8 (kfov_state_30027.json, kfov_state_30595.json, kfov_state_30596.json, kfov_state_30597.json, kfov_state_30598.json, kfov_state_30599.json, kfov_state_43481.json, kfov_state_43482.json)

| key group | hits |
|---|---|
| gemm | 411718 |
| idx | 9792 |
| mhc | 87024 |
| smla | 50804 |
| topk | 48876 |

| key | hits |
|---|---|
| gemm | 411718 |
| topk | 47040 |
| mhc_boundary | 37296 |
| mhc_norm | 37296 |
| mhc_norm_rowxcd | 12432 |
| smla_orig_big_nb2048 | 10032 |
| idx_plain | 6732 |
| idx_page8 | 2448 |
| topk_orig_e128 | 1836 |
| smla_gen_n180 | 912 |
| smla_gen_n192 | 912 |
| smla_gen_n240 | 912 |
| smla_n108 | 912 |
| smla_n12 | 912 |
| smla_n120 | 912 |
| smla_n132 | 912 |
| smla_n144 | 912 |
| smla_n156 | 912 |
| smla_n168 | 912 |
| smla_n18 | 912 |
| smla_n24 | 912 |
| smla_n30 | 912 |
| smla_n36 | 912 |
| smla_n42 | 912 |
| smla_n48 | 912 |
| smla_n6 | 912 |
| smla_n60 | 912 |
| smla_n72 | 912 |
| smla_n84 | 912 |
| smla_n96 | 912 |
| smla_orig_untuned_n1008 | 912 |
| smla_orig_untuned_n264 | 912 |
| smla_orig_untuned_n288 | 912 |
| smla_orig_untuned_n312 | 912 |
| smla_orig_untuned_n336 | 912 |
| smla_orig_untuned_n360 | 912 |
| smla_orig_untuned_n384 | 912 |
| smla_orig_untuned_n432 | 912 |
| smla_orig_untuned_n480 | 912 |
| smla_orig_untuned_n528 | 912 |
| smla_orig_untuned_n576 | 912 |
| smla_orig_untuned_n624 | 912 |
| smla_orig_untuned_n672 | 912 |
| smla_orig_untuned_n720 | 912 |
| smla_orig_untuned_n768 | 912 |
| smla_orig_untuned_n816 | 912 |
| smla_orig_untuned_n864 | 912 |
| smla_orig_untuned_n912 | 912 |
| smla_orig_untuned_n960 | 912 |
| idx_source | 612 |
| smla_orig_swa_only_n120 | 84 |
| smla_orig_swa_only_n1200 | 84 |
| smla_orig_swa_only_n240 | 84 |
| smla_orig_swa_only_n30 | 84 |
| smla_orig_swa_only_n360 | 84 |
| smla_orig_swa_only_n480 | 84 |
| smla_orig_swa_only_n60 | 84 |
| smla_orig_swa_only_n720 | 84 |
| smla_orig_swa_only_n960 | 84 |
| smla_orig_swa_only_n1008 | 48 |


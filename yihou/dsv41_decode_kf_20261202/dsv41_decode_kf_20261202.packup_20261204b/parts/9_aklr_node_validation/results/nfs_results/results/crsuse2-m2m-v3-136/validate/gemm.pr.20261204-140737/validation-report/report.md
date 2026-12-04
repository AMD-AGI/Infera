## AKLR validation: passed

head `bdd6566976ea` · base `61fb0fce43f8` · MI355X gfx950 ×2 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| validator | status | findings | elapsed seconds |
| --- | --- | --- | --- |
| audit | passed | 0 | 0.4 |
| bench | passed | 0 | 81.0 |

### audit

### bench

protocol 79641a0229d579ec: 3 trials, each checked, then timed once per participant in a 20 ms graph, on a serving trace's call each where it has some; the ratio is their geometric mean; Hard Entry 1.05, Soft Entry 1.03, Retain 0.99

| schema | workload | verdict | versus | ratio | speedup | candidate ms | opponent ms | inputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=6 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.092 | 1.092 | 0.0052 | 0.0057 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=12 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.145 | 1.145 | 0.0058 | 0.0066 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=18 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.154 | 1.154 | 0.0058 | 0.0067 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=24 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.172 | 1.172 | 0.0058 | 0.0068 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=30 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.172 | 1.172 | 0.0059 | 0.0069 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=36 | not&#95;faster (demoted) | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.044 | 1.044 | 0.0071 | 0.0075 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=42 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.205 | 1.205 | 0.0062 | 0.0074 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=48 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.195 | 1.195 | 0.0063 | 0.0075 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=60 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.065 | 1.065 | 0.0072 | 0.0077 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=72 | not&#95;faster (demoted) | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.037 | 1.037 | 0.0078 | 0.0082 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=108 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.306 | 1.306 | 0.0080 | 0.0105 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=120 | not&#95;faster (demoted) | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.025 | 1.025 | 0.0098 | 0.0100 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=132 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.221 | 1.221 | 0.0096 | 0.0117 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=144 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.231 | 1.231 | 0.0095 | 0.0117 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=156 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.069 | 1.069 | 0.0110 | 0.0118 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=168 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.058 | 1.058 | 0.0112 | 0.0119 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=180 | not&#95;faster (demoted) | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.037 | 1.037 | 0.0117 | 0.0121 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=192 | not&#95;faster (demoted) | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.032 | 1.032 | 0.0118 | 0.0122 | drawn |
| triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 | m=240 | not&#95;faster (demoted) | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.004 | 1.004 | 0.0123 | 0.0123 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=6 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.151 | 1.151 | 0.0083 | 0.0096 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=12 | not&#95;faster (demoted) | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.028 | 1.028 | 0.0090 | 0.0091 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=18 | not&#95;faster (demoted) | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.007 | 1.007 | 0.0093 | 0.0092 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=24 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.058 | 1.058 | 0.0092 | 0.0096 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=30 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.079 | 1.079 | 0.0093 | 0.0099 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=48 | not&#95;faster (demoted) | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.028 | 1.028 | 0.0102 | 0.0103 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=72 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.239 | 1.239 | 0.0110 | 0.0137 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=84 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.250 | 1.250 | 0.0112 | 0.0140 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=96 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.255 | 1.255 | 0.0114 | 0.0144 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=108 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.251 | 1.251 | 0.0119 | 0.0148 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=120 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.147 | 1.147 | 0.0120 | 0.0139 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=132 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.320 | 1.320 | 0.0134 | 0.0177 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=144 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.320 | 1.320 | 0.0138 | 0.0182 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=156 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.239 | 1.239 | 0.0142 | 0.0176 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=168 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.305 | 1.305 | 0.0148 | 0.0193 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=180 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.305 | 1.305 | 0.0151 | 0.0197 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=192 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.299 | 1.299 | 0.0154 | 0.0202 | drawn |
| triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af | m=240 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.088 | 1.088 | 0.0178 | 0.0195 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=6 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.112 | 1.112 | 0.0074 | 0.0081 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=12 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.120 | 1.120 | 0.0077 | 0.0086 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=24 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.098 | 1.098 | 0.0085 | 0.0094 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=30 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.195 | 1.195 | 0.0082 | 0.0098 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=36 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.228 | 1.228 | 0.0099 | 0.0121 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=42 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.258 | 1.258 | 0.0098 | 0.0122 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=48 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.229 | 1.229 | 0.0100 | 0.0122 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=132 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.090 | 1.090 | 0.0147 | 0.0160 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=144 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.136 | 1.136 | 0.0145 | 0.0164 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=156 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.134 | 1.134 | 0.0147 | 0.0166 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=168 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.116 | 1.116 | 0.0154 | 0.0171 | drawn |
| triton/mxfp8&#95;linear&#95;n4608&#95;k5120/0362e48e | m=240 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.120 | 1.120 | 0.0198 | 0.0221 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=6 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.295 | 1.295 | 0.0041 | 0.0054 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=12 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.204 | 1.204 | 0.0046 | 0.0055 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=18 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.438 | 1.438 | 0.0047 | 0.0067 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=24 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.393 | 1.393 | 0.0048 | 0.0068 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=30 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.368 | 1.368 | 0.0049 | 0.0068 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=36 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.414 | 1.414 | 0.0058 | 0.0082 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=42 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.417 | 1.417 | 0.0058 | 0.0082 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=48 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.416 | 1.416 | 0.0059 | 0.0083 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=60 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.389 | 1.389 | 0.0061 | 0.0085 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=72 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.475 | 1.475 | 0.0066 | 0.0097 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=84 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.755 | 1.755 | 0.0067 | 0.0118 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=96 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.733 | 1.733 | 0.0068 | 0.0118 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=108 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.272 | 1.272 | 0.0075 | 0.0095 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=120 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.274 | 1.274 | 0.0077 | 0.0098 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=132 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.235 | 1.235 | 0.0077 | 0.0095 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=144 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.228 | 1.228 | 0.0077 | 0.0095 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=156 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.231 | 1.231 | 0.0078 | 0.0096 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=168 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.238 | 1.238 | 0.0078 | 0.0097 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=180 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.223 | 1.223 | 0.0081 | 0.0099 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=192 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.215 | 1.215 | 0.0082 | 0.0100 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k2304/8ef3ccc0 | m=240 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.130 | 1.130 | 0.0104 | 0.0117 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k8192/9ee0facd | m=132 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.163 | 1.163 | 0.0202 | 0.0237 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k8192/9ee0facd | m=144 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.200 | 1.200 | 0.0202 | 0.0245 | drawn |
| triton/mxfp8&#95;linear&#95;n5120&#95;k8192/9ee0facd | m=156 | passed | baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline | 1.207 | 1.207 | 0.0202 | 0.0247 | drawn |

#### Demotions

- `not_faster` triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 / m=36: ratio 1.044 over the baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline does not clear hard&#95;entry
- `not_faster` triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 / m=72: ratio 1.037 over the baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline does not clear hard&#95;entry
- `not_faster` triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 / m=120: ratio 1.025 over the baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline does not clear hard&#95;entry
- `not_faster` triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 / m=180: ratio 1.037 over the baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline does not clear hard&#95;entry
- `not_faster` triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 / m=192: ratio 1.032 over the baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline does not clear hard&#95;entry
- `not_faster` triton/mxfp8&#95;linear&#95;n1792&#95;k5120/c1f07369 / m=240: ratio 1.004 over the baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline does not clear hard&#95;entry
- `not_faster` triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af / m=12: ratio 1.028 over the baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline does not clear hard&#95;entry
- `not_faster` triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af / m=18: ratio 1.007 over the baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline does not clear hard&#95;entry
- `not_faster` triton/mxfp8&#95;linear&#95;n32768&#95;k1280/e747c5af / m=48: ratio 1.028 over the baseline aklr.plugins.sglang.layers.mxfp8&#95;linear.baseline.Mxfp8LinearBaseline does not clear hard&#95;entry

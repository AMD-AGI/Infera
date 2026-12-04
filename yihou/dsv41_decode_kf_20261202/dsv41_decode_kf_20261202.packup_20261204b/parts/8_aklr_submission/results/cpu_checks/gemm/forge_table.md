
## triton/mxfp8_linear_n1792_k5120 (wqkv_a), 19 workloads, Forge 1.058x - 1.287x
  m=6     1.287x  4.431 us vs 5.703 us  sqnr 55.6 dB
  m=12    1.164x  4.898 us vs 5.701 us  sqnr 55.5 dB
  m=18    1.246x  4.600 us vs 5.732 us  sqnr 55.6 dB
  m=24    1.248x  4.633 us vs 5.782 us  sqnr 55.5 dB
  m=30    1.157x  5.063 us vs 5.858 us  sqnr 55.6 dB
  m=36    1.273x  5.310 us vs 6.762 us  sqnr 55.6 dB
  m=42    1.251x  5.451 us vs 6.822 us  sqnr 55.6 dB
  m=48    1.239x  5.484 us vs 6.797 us  sqnr 55.6 dB
  m=60    1.058x  6.512 us vs 6.891 us  sqnr 55.6 dB
  m=72    1.127x  6.627 us vs 7.470 us  sqnr 55.6 dB
  m=108   1.258x  7.000 us vs 8.810 us  sqnr 55.6 dB
  m=120   1.192x  7.349 us vs 8.762 us  sqnr 55.6 dB
  m=132   1.231x  7.983 us vs 9.826 us  sqnr 55.6 dB
  m=144   1.191x  8.308 us vs 9.895 us  sqnr 55.6 dB
  m=156   1.109x  9.016 us vs 10.000 us  sqnr 55.6 dB
  m=168   1.082x  9.438 us vs 10.216 us  sqnr 55.6 dB
  m=180   1.091x  9.470 us vs 10.337 us  sqnr 55.6 dB
  m=192   1.099x  9.502 us vs 10.445 us  sqnr 55.6 dB
  m=240   1.078x  10.016 us vs 10.793 us  sqnr 55.6 dB
  not listed: m=84 1.041x, m=96 1.047x

## triton/mxfp8_linear_n32768_k1280 (wq_b), 18 workloads, Forge 1.066x - 1.272x
  m=6     1.205x  7.973 us vs 9.610 us  sqnr 55.6 dB
  m=12    1.174x  8.091 us vs 9.497 us  sqnr 55.6 dB
  m=18    1.123x  8.432 us vs 9.471 us  sqnr 55.6 dB
  m=24    1.228x  8.497 us vs 10.438 us  sqnr 55.6 dB
  m=30    1.225x  8.709 us vs 10.666 us  sqnr 55.6 dB
  m=48    1.066x  9.578 us vs 10.213 us  sqnr 55.6 dB
  m=72    1.214x  10.870 us vs 13.191 us  sqnr 55.6 dB
  m=84    1.218x  10.999 us vs 13.402 us  sqnr 55.6 dB
  m=96    1.203x  11.280 us vs 13.567 us  sqnr 55.6 dB
  m=108   1.214x  11.345 us vs 13.773 us  sqnr 55.6 dB
  m=120   1.132x  11.701 us vs 13.245 us  sqnr 55.6 dB
  m=132   1.227x  13.173 us vs 16.161 us  sqnr 55.6 dB
  m=144   1.233x  13.374 us vs 16.486 us  sqnr 55.6 dB
  m=156   1.272x  13.587 us vs 17.289 us  sqnr 55.6 dB
  m=168   1.198x  14.001 us vs 16.768 us  sqnr 55.6 dB
  m=180   1.176x  14.643 us vs 17.220 us  sqnr 55.6 dB
  m=192   1.168x  14.900 us vs 17.406 us  sqnr 55.6 dB
  m=240   1.197x  17.083 us vs 20.454 us  sqnr 55.6 dB
  not listed: m=36 1.033x, m=42 1.043x, m=60 1.044x

## triton/mxfp8_linear_n5120_k8192 (wo_b), 3 workloads, Forge 1.252x - 1.295x
  m=132   1.274x  18.110 us vs 23.077 us  sqnr 55.6 dB
  m=144   1.295x  18.397 us vs 23.826 us  sqnr 55.6 dB
  m=156   1.252x  19.270 us vs 24.121 us  sqnr 55.6 dB
  not listed: m=6 1.040x, m=12 1.025x, m=18 1.027x, m=24 1.030x, m=30 1.013x, m=36 1.029x, m=42 1.027x, m=48 1.018x, m=60 1.010x, m=72 1.175x, m=84 1.184x, m=96 1.184x, m=108 1.107x, m=120 1.085x, m=168 1.020x, m=180 0.997x, m=192 0.999x, m=240 1.288x

## triton/mxfp8_linear_n4608_k5120 (gate_up), 12 workloads, Forge 1.063x - 1.331x
  m=6     1.205x  6.545 us vs 7.886 us  sqnr 55.5 dB
  m=12    1.111x  7.165 us vs 7.957 us  sqnr 55.6 dB
  m=24    1.065x  7.746 us vs 8.253 us  sqnr 55.6 dB
  m=30    1.097x  7.828 us vs 8.589 us  sqnr 55.6 dB
  m=36    1.154x  8.875 us vs 10.243 us  sqnr 55.6 dB
  m=42    1.153x  8.868 us vs 10.229 us  sqnr 55.6 dB
  m=48    1.143x  9.050 us vs 10.341 us  sqnr 55.6 dB
  m=132   1.331x  11.828 us vs 15.746 us  sqnr 55.6 dB
  m=144   1.263x  12.785 us vs 16.143 us  sqnr 55.6 dB
  m=156   1.158x  14.094 us vs 16.327 us  sqnr 55.6 dB
  m=168   1.129x  14.863 us vs 16.783 us  sqnr 55.6 dB
  m=240   1.063x  19.160 us vs 20.371 us  sqnr 55.6 dB
  not listed: m=18 1.039x, m=60 1.049x, m=72 1.164x, m=84 1.144x, m=96 1.110x, m=108 1.098x, m=120 1.000x, m=180 0.997x, m=192 0.998x

## triton/mxfp8_linear_n5120_k2304 (down), 21 workloads, Forge 1.110x - 1.700x
  m=6     1.700x  3.981 us vs 6.769 us  sqnr 55.6 dB
  m=12    1.627x  4.174 us vs 6.790 us  sqnr 55.6 dB
  m=18    1.362x  4.364 us vs 5.946 us  sqnr 55.6 dB
  m=24    1.351x  4.415 us vs 5.964 us  sqnr 55.6 dB
  m=30    1.266x  4.753 us vs 6.016 us  sqnr 55.6 dB
  m=36    1.211x  5.235 us vs 6.340 us  sqnr 55.6 dB
  m=42    1.197x  5.353 us vs 6.410 us  sqnr 55.6 dB
  m=48    1.199x  5.452 us vs 6.538 us  sqnr 55.6 dB
  m=60    1.159x  5.763 us vs 6.680 us  sqnr 55.6 dB
  m=72    1.463x  6.150 us vs 8.997 us  sqnr 55.6 dB
  m=84    1.459x  6.207 us vs 9.056 us  sqnr 55.6 dB
  m=96    1.410x  6.397 us vs 9.021 us  sqnr 55.6 dB
  m=108   1.290x  7.342 us vs 9.473 us  sqnr 55.6 dB
  m=120   1.254x  7.601 us vs 9.536 us  sqnr 55.6 dB
  m=132   1.389x  6.721 us vs 9.335 us  sqnr 55.6 dB
  m=144   1.314x  6.886 us vs 9.050 us  sqnr 55.6 dB
  m=156   1.294x  7.242 us vs 9.369 us  sqnr 55.6 dB
  m=168   1.259x  7.474 us vs 9.412 us  sqnr 55.6 dB
  m=180   1.208x  7.834 us vs 9.463 us  sqnr 55.6 dB
  m=192   1.204x  7.918 us vs 9.533 us  sqnr 55.6 dB
  m=240   1.110x  10.104 us vs 11.213 us  sqnr 55.6 dB

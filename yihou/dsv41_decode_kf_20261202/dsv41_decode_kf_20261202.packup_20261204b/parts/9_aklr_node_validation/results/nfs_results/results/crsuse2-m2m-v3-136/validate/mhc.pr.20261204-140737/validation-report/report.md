## AKLR validation: passed

head `753e54610a34` · base `61fb0fce43f8` · MI355X gfx950 ×4 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| validator | status | findings | elapsed seconds |
| --- | --- | --- | --- |
| audit | passed | 0 | 0.4 |
| bench | passed | 0 | 32.7 |

### audit

### bench

protocol 79641a0229d579ec: 3 trials, each checked, then timed once per participant in a 20 ms graph, on a serving trace's call each where it has some; the ratio is their geometric mean; Hard Entry 1.05, Soft Entry 1.03, Retain 0.99

| schema | workload | verdict | versus | ratio | speedup | candidate ms | opponent ms | inputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=6 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.989 | 2.020 | 0.0075 | 0.0149 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=12 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.884 | 1.884 | 0.0079 | 0.0150 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=18 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.930 | 1.930 | 0.0078 | 0.0150 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=24 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.898 | 1.898 | 0.0079 | 0.0151 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=30 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.884 | 1.884 | 0.0081 | 0.0153 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=36 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.860 | 1.860 | 0.0082 | 0.0153 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=42 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.882 | 1.882 | 0.0082 | 0.0155 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=48 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.802 | 1.802 | 0.0085 | 0.0153 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=60 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.859 | 1.859 | 0.0089 | 0.0167 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=72 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.840 | 1.840 | 0.0091 | 0.0168 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=84 | numeric&#95;mismatch (demoted) | baseline | - | - | - | - | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=96 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.754 | 1.754 | 0.0095 | 0.0166 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=108 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.762 | 1.762 | 0.0107 | 0.0187 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=120 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.770 | 1.770 | 0.0107 | 0.0189 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=132 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.807 | 1.807 | 0.0110 | 0.0199 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=144 | numeric&#95;mismatch (demoted) | baseline | - | - | - | - | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=156 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.835 | 1.835 | 0.0114 | 0.0208 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=168 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.835 | 1.835 | 0.0115 | 0.0211 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=180 | numeric&#95;mismatch (demoted) | baseline | - | - | - | - | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=192 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.754 | 1.754 | 0.0120 | 0.0210 | drawn |
| triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 | n&#95;tokens=240 | passed | baseline aklr.plugins.sglang.models.deepseek&#95;v4&#95;hc&#95;boundary&#95;norm.baseline.HcBoundaryNormBaseline | 1.671 | 1.671 | 0.0142 | 0.0237 | drawn |

#### Demotions

- `numeric_mismatch` triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 / n&#95;tokens=84: trial 1: y: violation&#95;fraction 2.33e-06, peak&#95;bound&#95;multiple 1.05, 0 non-finite mismatches
- `numeric_mismatch` triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 / n&#95;tokens=144: trial 0: pre&#95;out: violation&#95;fraction 0.00174, peak&#95;bound&#95;multiple 1.63, 0 non-finite mismatches; post&#95;out: violation&#95;fraction 0.00174, peak&#95;bound&#95;multiple 1.18, 0 non-finite mismatches
- `numeric_mismatch` triton/deepseek&#95;v4&#95;hc&#95;boundary&#95;norm&#95;mxfp8&#95;hc&#95;mult4&#95;hidden&#95;size5120&#95;n&#95;mix24/302dc229 / n&#95;tokens=180: trial 0: y: violation&#95;fraction 1.09e-06, peak&#95;bound&#95;multiple 2.32, 0 non-finite mismatches

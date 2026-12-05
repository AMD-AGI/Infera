import torch
from tests.op_case import OpCase
c = OpCase.of("mxfp8_linear@1.0")
inp = c.inputs()
print({k: (v.dtype, tuple(v.shape)) for k, v in inp.items()})
ref = c.contract.reference.reference(**inp)["out"]
x = inp["x"].double(); w = inp["w"].double()
sx = torch.exp2(inp["x_scale"].view(torch.uint8).double() - 127); sw = torch.exp2(inp["w_scale"].view(torch.uint8).double() - 127)
a = x * sx.repeat_interleave(32, 1); b = w * sw.repeat_interleave(32, 0).repeat_interleave(32, 1)
exp = a @ b.T
err = (ref.double() - exp); snr = 10 * torch.log10((exp**2).sum() / (err**2).sum())
print("ref dtype", ref.dtype, "SQNR dB vs float64", float(snr))
# uint8 storage gives the same reference
inp2 = dict(inp, x_scale=inp["x_scale"].view(torch.uint8), w_scale=inp["w_scale"].view(torch.uint8))
print("uint8 storage equal:", torch.equal(c.contract.reference.reference(**inp2)["out"], ref))

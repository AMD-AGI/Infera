"""HIP device index -> PCI bus id and NUMA node (rocm-smi numbering differs from HIP's)."""
import torch
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    bus = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}"
    try: numa = open(f"/sys/bus/pci/devices/{bus}.0/numa_node").read().strip()
    except Exception: numa = "?"
    print(i, bus, "numa", numa)

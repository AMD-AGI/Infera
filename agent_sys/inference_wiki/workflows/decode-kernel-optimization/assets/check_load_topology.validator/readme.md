# Check load topology

Compare independently observed decoder attention-DP rank labels in the verified baseline and load-shape extracts before dispatching profiling. Require agreement with the declared decode placement and reject missing or incomplete rank labels. The native reference uses rank identities 0–3; other deployments use their actual observed topology. A deployment without attention DP has a single expected rank (0); the extract must retain an explicit DP0 identity. If the engine omits it, record rank identity in the capture before using this gate.

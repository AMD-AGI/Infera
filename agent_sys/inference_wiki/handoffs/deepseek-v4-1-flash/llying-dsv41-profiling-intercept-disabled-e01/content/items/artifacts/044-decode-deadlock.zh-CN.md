33: ### 2.2 证据链：分段执行器 × rocprofiler-sdk 队列拦截
64: 3. `DEBUG_CLR_DISABLE_ORDERING_EDGE=1`：只撤掉 device-resident ordering edge，拦截仍在。#15544 的晚到递减机制和它无关，预计不够；未测。
83: - c-noreg 出现过 1 次 308 ms 的启动（a-noreg 最长 60 ms）。说明去掉拦截后分段执行器的等待路径仍可能偶尔变慢，不能排除分段执行器自身还有更低频的问题。所以 c20 必须在真实 AgentX 上按第 5 节验证，微基准不能替代。

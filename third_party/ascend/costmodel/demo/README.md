# A5 UB 救援 Demo

本示例从算子源码编译一个固定配置，在确认 UB 溢出后调用与 TA 调优器共用的候选生成和筛选逻辑。默认运行 Q4 的 P09。编译验证使用 CPU 环境和 A5 目标工具链，无需占用 NPU。

## 启动

将有权使用的 `Q3TritonKernel` 和 `Q4TritonKernel` 放在 TA 仓库的同级目录。仅运行一个套件时只需准备对应仓库。已验证快照为 Q3 `7bc34080` 和 Q4 `72b32a6c`。此目录只提供静态参数和入口信息。运行前请核对文末的环境要求。

在 Windows PowerShell 中，从 TA 仓库根目录执行以下命令。启动脚本默认使用 Ubuntu-vTriton 发行版的默认用户。可用 `$env:UB_WSL_DISTRO` 指定其他发行版。

```powershell
$demo = ".\third_party\ascend\costmodel\demo\run_ub.cmd"
& $demo --list
& $demo --case P09
& $demo --case _silu_forward --verify 5
& $demo --suite Q3
& $demo --suite Q4
& $demo --suite all
```

从 Linux 或 WSL 的 TA 根目录使用 `bash third_party/ascend/costmodel/demo/run.sh --suite all`。输出目录为工作区的 `reports/demo-时间戳/`。可用 `--out` 指定 Linux 父目录。每次新建目录，保留旧结果。

## 用例范围

套件按 [cases.json](cases.json) 中的代表用例运行。每个用例固定一份静态签名和压力 tiling，原始调优池只有一条配置。脚本读取同级 Q3TritonKernel、Q4TritonKernel 中的真实 JIT 函数，保留算子数学逻辑，剥离外层设备测试和调优装饰器，直接驱动离线前端。这里不执行整仓 pytest、设备端数值校验、性能评分或 do_bench。

| 套件 | ID | 入口 | 观察重点 |
|---|---|---|---|
| Q4 | P09 | fused_recurrent_delta_rule_bwd_kernel | 静态 CV，S1，切换 VF |
| Q4 | P38 | _prefill_topk_from_score_kernel | 无放行候选时检查未知与对照 |
| Q4 | Q023_03 | chunk_fwd_kernel_o_npu_kernel | 流水 2210，S2，开启预取，调整 CV 槽数 |
| Q3 | H195 | _silu_forward | S2 切换为单份 UB |
| Q3 | P196 | _silu_backward | 多缓冲与静态路径去重 |

扩充用例可复制清单中的记录，填写相对于套件仓库的 path、kernel、运行时类型 types、静态常量 constants、warps、stages。可选 cv 为 [vec, cross, gm, outer]，缺省关闭。preload 缺省关闭。helpers 只列同文件 JIT 依赖。用 `--manifest /mnt/d/.../my_cases.json` 加载自己的清单，仅使用可信源码。依赖外部 Python 辅助函数或额外设备环境的算子需要适配。

## 触发与结果

1. 对原始配置执行 A5 交叉编译。只有确认 UB 溢出且拿到对应的 PlanMemory 前 IR 后才展开。编译成功时只写基线，其他失败单独报错。
2. 使用 [project_pool](../../backend/runtime/ub_rescue.py) 与线上调优共用候选生成、预算判断和静态等价去重。按布局补 TTAdapter，必要时重放 VF 边界。三个特性共同作用于同一批 MemoryEntry。
3. 每组先将 6,270 条请求写入 `<ID>_frozen.csv`，再对少量候选独立编译。默认每组最多 3 条，`--verify N` 可指定 1 至 99 条。优先单特性变化，先抽一条放行代表，再选超限对照、动态布局代表或未知项。编译对照只供检验，不能计为救援。
4. 只有原始 UB 溢出、候选通过筛选、独立编译有二进制且 UB 分配记录通过交叉核对，才打印 **救援成功 · 离线编译**。未确认救回不代表无解。进程成功表示跑测完成，实际救回情况看 summary.csv。
5. 只在独立验证遇到含未调用 backup 函数的失败模块时，允许在诊断副本中跳过该函数再运行本地规划。必须与原始编译失败产生的 UB 地址终点逐字节一致，标为 verified_backup_replay。原始失败基线不走这条诊断路径，生产逻辑不受影响。

| 文件 | 用途 |
|---|---|
| summary.csv | 每组原始需求、容量、请求数、去重后放行数 trials、抽查数 checked、配对数 paired、严格达标数 lt20、误判与漏判、编译成功的放行数 rescued |
| *_baseline.csv | 原始配置及编译结果 |
| *_frozen.csv | 先冻结的模型预测，未填写独立参考 |
| *_candidates.csv | 全部请求及抽查结果，未抽查行不填参考和误差 |
| verified_all.csv | 本次所有用例的抽查总表 |
| *_verified.csv | 只看抽查对象，优先阅读 |
| *_errors.txt | 存在执行异常时保存本地诊断 |

| 主要列 | 含义 |
|---|---|
| case、id、operator、tiling、options | 用例、候选、内核、静态参数、完整请求 |
| cv、mb、preload、vf | CV 四位依次为核内、跨核、GM、外循环。S 表示 stages，M 后依次为 GM、L1、L0C、UB 份数。actual_cv 为独立编译的实际流水开关 |
| action | trial 为可试编译的代表，shared 为共享代表，over 为模型判超限，unknown 为证据不足 |
| pred_B、compiler_B、capacity_B | 模型预测、独立编译参考、容量，均为字节。成功取 UB 分配峰值，溢出取编译器所需字节 |
| error_B、APE_pct、lt20 | 预测减参考、绝对相对误差百分数、严格小于 20%。等于 20% 不达标 |
| status、evidence、decision | 编译状态、证据来源、容量判断。TP/TN 为正确判溢出/安全，FP 为误判溢出，FN 为漏判溢出 |
| reason、vf_status、binding、shared_with | 预测依据、VF 重放信息、子块绑定、共享代表 ID |
| adapter_ms、vf_ms、ub_ms、prediction_ms | 补前端、VF 重放、其余建模和上述合计，共享工作只记首次执行 |
| compile_ms | 独立验证的容器调用耗时，含启动及后端编译，不含前端构建和额外诊断重放 |

## 维护入口

[dual_ir.py](../ub/dual_ir.py) 的 _Scope.project 负责顺序。新增规则时先确定对象所有权，再改变副本或别名，最后统一做地址排布。

| 文件 | 规则边界 |
|---|---|
| [entry_cv.py](../ub/entry_cv.py) | 识别旋转槽、替换缓冲组、切分形状及跨核临时空间 |
| [entry_multibuffer.py](../ub/entry_multibuffer.py) | 判断 DMA 副本和预取，避免重复放大已物化的流水槽，更新循环存活期 |
| [entry_vf.py](../ub/entry_vf.py) | 处理私有中间量、宽读窄写和最后一次读取后的地址共享 |
| [test_entry_rules.py](../../unittest/costmodel_ut/test_entry_rules.py) | 覆盖模块边界、别名读者、严格阈值、抽查与救援判定 |

## 环境要求

脚本使用缓存的原生库与当前工作树的 Python 后端。默认目标 Ascend950PR_9579，28 AIC、56 AIV，单次编译禁用设备和网络。在 Linux 或 WSL 中通过 `P`、`PYLIB`、`A5_CACHE`、`A5_IMAGE` 配置对应 Python、含 triton 的构建目录、离线工具目录和 CANN 镜像。A5_CACHE 需有 tools/bin/bishengir-compile、tools/bin/bishengir-opt、配套库、help 与 libdevice.10.bc。依赖 Docker 和相容的本机优化工具。原始 IR 放在临时目录，预测表与错误信息留在本地。


```bash
# 在 WSL 或 Linux 内设置，路径替换为实际安装目录
export P=/path/to/venv/bin/python
export PYLIB=/path/to/build/pylib
export A5_CACHE=/path/to/verified-toolchain
bash third_party/ascend/costmodel/demo/run.sh --case P09
```

`--list` 只依赖 Python 和本仓库代码。完整编译还需当前用户能运行 Docker、读取上述目录，并已在本地准备好离线镜像。输出开头的 `CSV →` 指向本次结果目录。

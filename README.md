# HJSSORA

**面向端边云协同计算的 DAG 任务卸载与资源分配仿真**

## I. 项目简介

本项目以 RayCloudSim 的 Python 离散事件仿真平台为基础，加入了有向无环图（DAG）任务建模，并实现了我们提出的 HJSSORA 算法。仿真场景由终端设备、边缘服务器和云服务器组成，用于研究子任务依赖如何影响卸载决策、网络传输和计算资源分配。[RayCloudSim 上游仓库](https://github.com/ZhangRui111/RayCloudSim.git)

应用以 DAG 表示，节点对应子任务，有向边表示执行依赖。只有所有前驱子任务完成后，后继子任务才可被调度。应用完成时间（TCT）从应用生成时刻起计，直到最后一个子任务完成。

### HJSSORA 的实现

- **子任务卸载**。多个 PPO 智能体根据就绪子任务和服务器资源状态选择卸载位置，策略使用 Transformer 聚合状态特征。
- **资源分配**。仿真环境实现了基于 KKT 条件的无线带宽和 CPU 分配。
- **服务缓存**。实现包含 D3QN 缓存策略。

相关论文使用 **HSORA** 指代其分层卸载与资源分配框架。论文中的卸载策略沿反向 DAG 边聚合后继子任务特征，再由 Transformer 编码就绪子任务和服务器状态。论文使用多智能体 PPO 决定卸载位置，并用凸优化分配带宽和 CPU，目标是降低平均 TCT。论文的题名、作者和会议见[引用](#v-引用)。

## II. 环境与安装

在仓库根目录使用 Python 3.10 安装依赖。SimPy 和 NetworkX 分别用于离散事件仿真和图建模，PyTorch 和 Tianshou 用于学习策略。

```shell
python -m pip install -r requirements.txt
```

## III. 快速开始

### 1. Hello World

运行单任务示例，观察任务从无线终端经接入节点传输到边缘节点的过程。

```shell
python -m examples.demo1
```

示例通过 `Scenario` 加载拓扑，通过 `Env` 提交并运行 `Task`，最后输出节点平均能耗。源码见 [examples/demo1.py](examples/demo1.py)。

### 2. 生成 DAG 并运行 HJSSORA

在本地生成三个 DAG 模板，然后在 CPU 上运行一轮小规模仿真。

```shell
python -m examples.DAG_examples.generate_layered_dag_artifact --count 3 --output-dir generated/dags
python -m examples.DAG_examples.demo10_dag --dag-template-dir generated/dags --episodes 1 --num-slots 1 --task-arrival-prob 1 --device cpu
```

终端输出包含应用完成时间（`DAG Makespan`）、应用成功率、能耗和缓存命中率。DAG 模板保存在 `generated/dags/`，模型权重和运行汇总生成在 `examples/DAG_examples/HJSSORA/NumberOfTDs/` 下。可用 `--episodes` 和 `--num-slots` 调整仿真规模，用 `--wireless-nodes` 选择终端数量对应的拓扑。拓扑文件见 [场景配置](examples/scenarios/configs/)。

### 3. 对比算法与可选编码器

论文比较了 D3QN、COFE、GTOA 和 RCO 等卸载方法。下表列出仓库中相应的算法入口。

| 方法 | 入口 |
| --- | --- |
| D3QN 卸载 | [HJSSORA_DQN.py](examples/DAG_examples/HJSSORA_DQN/HJSSORA_DQN.py) |
| COFE | [HJSSORA_COFE.py](examples/DAG_examples/HJSSORA_COFE/HJSSORA_COFE.py) |
| GTOA | [demo10_dag_GTOA.py](examples/DAG_examples/HJSSORA_GTOA/demo10_dag_GTOA.py) |
| RCO 随机卸载 | [RCO_HJSSORA.py](examples/DAG_examples/RCO_HJSSORA/RCO_HJSSORA.py) |

在仓库根目录可以通过模块路径查看参数，例如 `python -m examples.DAG_examples.HJSSORA_GTOA.demo10_dag_GTOA --help`。

如需启用服务依赖图编码，可以先训练服务依赖 GAT，再将生成的权重通过 `--pretrained-service-gat generated/service_dependency_gat_encoder.pt` 传给 HJSSORA。

```shell
python -m pip install torch-geometric
python -m examples.DAG_examples.pretrain_service_dependency_gat --dag-template-dir generated/dags --out generated/service_dependency_gat_encoder.pt --device cpu
```

## IV. 源码结构

| 路径 | 内容 |
| --- | --- |
| [core/](core/)、[zoo/](zoo/) | 仿真环境、DAG 任务模型、节点、链路和资源分配 |
| [policies/](policies/) | PPO、D3QN 等策略、图编码和状态聚合组件 |
| [examples/DAG_examples/](examples/DAG_examples/) | HJSSORA 主入口、DAG 生成、时隙变体和对比算法 |
| [examples/scenarios/](examples/scenarios/)、[eval/metrics/](eval/metrics/) | 场景类、拓扑配置和仿真指标 |

## V. 引用

本研究的论文已被 IEEE GLOBECOM 2026 录用，目前尚未在 IEEE Xplore 上线。

```bibtex
@inproceedings{li2026dependency,
  title     = {Dependency-Aware Task Offloading and Resource Allocation in Edge-Cloud Collaborative Computing},
  author    = {Li, Ziheng and Liu, Xiaoying and Zheng, Kechen},
  booktitle = {2026 IEEE Global Communications Conference (GLOBECOM)},
  year      = {2026}
}
```

上游 RayCloudSim 的引用如下。

```bibtex
@article{zhang2022osttd,
  title={OSTTD: Offloading of Splittable Tasks with Topological Dependence in Multi-Tier Computing Networks},
  author={Zhang, Rui and Chu, Xuesen and Ma, Ruhui and Zhang, Meng and Lin, Liwei and Gao, Honghao and Guan, Haibing},
  journal={IEEE Journal on Selected Areas in Communications},
  year={2022},
  publisher={IEEE}
}
```

## VI. 许可证

本项目沿用 RayCloudSim 的 MIT 许可证，并保留上游版权声明。[LICENSE](LICENSE)

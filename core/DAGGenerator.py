"""
Encapsulated DAG generator class (structure generation only)
Provides more modular and easy-to-use DAG structure generation with Task objects as nodes.
"""

import random
import math
import numpy as np
from matplotlib import pyplot as plt
import networkx as nx
from typing import List, Tuple, Dict, Union, Optional, Set
from dataclasses import dataclass, asdict
from core.GlobalParameter import GlobalParameter
from core.task import Task
import json
import pickle
import os
from datetime import datetime
import uuid


def sanitize_src_name(value: Optional[str]) -> str:
    """Normalize source node identifiers to remove underscores."""
    return Task.normalize_src_name(value)


DEFAULT_SERVICE_CATEGORIES = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
]

LEGACY_SERVICE_CATEGORY_ALIASES = {
    "Image Preprocessing": "A",
    "Feature Extraction": "B",
    "Object Detection": "C",
    "Image Segmentation": "D",
    "Image Classification": "E",
    "Face Recognition": "F",
    "OCR": "G",
    "Video Analysis": "H",
    "3D Reconstruction": "I",
    "Image Enhancement": "J",
    "Entry Node": "S",
    "Exit Node": "X",
}

SPECIAL_NODE_SERVICE_CATEGORIES = {
    "Start": "S",
    "Exit": "X",
}


def normalize_service_category(value: Optional[Union[str, int]]) -> str:
    """Map legacy labels to single-letter service categories."""
    if value is None:
        return ""
    normalized = str(value).strip()
    if not normalized:
        return ""
    alias = LEGACY_SERVICE_CATEGORY_ALIASES.get(normalized)
    if alias:
        return alias
    if len(normalized) == 1 and normalized.isalpha():
        return normalized.upper()
    for char in normalized:
        if char.isalpha():
            return char.upper()
    return normalized

DEFAULT_TASK_SIZE_RANGE = GlobalParameter.Task_size

@dataclass
class DAGConfig:
    """DAG generation configuration class"""
    n: int = 10                    # DAG节点数量
    max_out: int = 2               # 节点最大出度
    alpha: float = 1.0             # DAG形状参数
    beta: float = 1.0              # DAG规律性参数

    # 跨层连接控制
    allow_cross_layer: bool = False       # 是否允许跨层连接（跳层边）
    cross_layer_prob: float = 0.2         # 每个候选跨层对被采样为边的概率（0~1）

    # 边数控制
    edge_density: float = 0.6             # 层间边密度 (0.0-1.0)，控制每层连接的紧密程度
    min_edges_per_layer: int = 1          # 每层之间的最小边数
    max_edges_per_layer: int = None       # 每层之间的最大边数（None表示无限制）
    balance_degree: bool = True           # 是否平衡度数分布

    # Exit节点入度控制
    min_exit_in_degree: int = 1           # Exit节点最小入度
    max_exit_in_degree: int = None        # Exit节点最大入度（None表示无限制）

    # 随机参数集合
    dag_size_options: List[int] = None
    max_out_options: List[int] = None
    alpha_options: List[float] = None
    beta_options: List[float] = None
    
    # Node attribute configuration - service categories
    service_categories: List[str] = None      # Optional service category list
    service_category_weights: List[float] = None  # Weights for each service category (for random assignment)
    
    # Task attribute configuration - for Task object generation
    task_size_range: Tuple[int, int] = GlobalParameter.Task_size  # Task size range in bits
    cycles_per_bit_range: Tuple[int, int] = GlobalParameter.Cycles_Per_bit_range  # CPU cycles per bit range
    deadline_multiplier_range: Tuple[float, float] = (1.5, 5.0)  # Deadline as multiplier of estimated execution time
    
    # Network topology configuration
    network_node_names: List[str] = None  # 网络拓扑中的节点名称列表 (如 ['n0', 'n1', ..., 'n11'])

    def __post_init__(self):
        if self.dag_size_options is None:
            self.dag_size_options = [5, 6, 7, 8, 9, 10, 11, 12]
        if self.max_out_options is None:
            self.max_out_options = [1, 2, 3]
        if self.alpha_options is None:
            self.alpha_options = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
        if self.beta_options is None:
            self.beta_options = [0.5, 1.0, 2.0]

        service_cfg = GlobalParameter.get_service_defaults()
        if self.service_categories is None:
            service_categories = service_cfg.get("categories")
            if service_categories:
                self.service_categories = [
                    normalize_service_category(value)
                    or DEFAULT_SERVICE_CATEGORIES[index % len(DEFAULT_SERVICE_CATEGORIES)]
                    for index, value in enumerate(service_categories)
                ]
            else:
                self.service_categories = list(DEFAULT_SERVICE_CATEGORIES)
        else:
            self.service_categories = [
                normalize_service_category(value)
                or DEFAULT_SERVICE_CATEGORIES[index % len(DEFAULT_SERVICE_CATEGORIES)]
                for index, value in enumerate(self.service_categories)
            ]

        if self.service_category_weights is None:
            weights = service_cfg.get("category_weights")
            if weights and len(weights) == len(self.service_categories):
                self.service_category_weights = list(weights)
            else:
                self.service_category_weights = [1.0] * len(self.service_categories)
        elif len(self.service_category_weights) != len(self.service_categories):
            self.service_category_weights = [1.0] * len(self.service_categories)

        if self.max_edges_per_layer is None:
            estimated_layer_size = max(1, self.n // 4)
            self.max_edges_per_layer = max(3, int(estimated_layer_size * self.edge_density * 2))

        if self.max_exit_in_degree is None:
            self.max_exit_in_degree = max(2, self.n // 2)

        if self.network_node_names is None:
            self.network_node_names = [f"n{i}" for i in range(12)]  # ['n0', 'n1', ..., 'n11']


@dataclass
class DAGResult:
    """DAG generation result class"""
    edges: List[Tuple]             # 边信息
    in_degree: List[int]           # 入度列表
    out_degree: List[int]          # 出度列表
    position: Dict                 # 节点位置信息
    node_attributes: Dict          # 节点属性信息 {node_id: {attribute_name: value}}
    tasks: Dict = None             # 任务对象 {node_id: Task}
    
    # 元数据信息
    dag_id: str = None             # DAG唯一标识符
    generation_time: str = None    # 生成时间
    config_snapshot: Dict = None   # 生成时的配置快照
    metadata: Dict = None          # 额外的元数据信息

    ddl : int = None               # 整体DAG的截止期限（可选）
    
    def __post_init__(self):
        """初始化后处理，自动生成元数据"""
        if self.dag_id is None:
            self.dag_id = str(uuid.uuid4())
        if self.generation_time is None:
            self.generation_time = datetime.now().isoformat()
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict:
        '''Serialize result as a dictionary with normalized categories.'''
        result_dict = asdict(self)

        if self.tasks:
            result_dict['tasks'] = {}
            for node_id, task in self.tasks.items():
                if hasattr(task, 'to_dict'):
                    task_dict = task.to_dict()
                    if 'id' not in task_dict and hasattr(task, 'id'):
                        task_dict['id'] = getattr(task, 'id')
                    if 'src_name' in task_dict:
                        task_dict['src_name'] = sanitize_src_name(task_dict['src_name'])
                    if 'service_category' in task_dict:
                        task_dict['service_category'] = normalize_service_category(
                            task_dict['service_category']
                        )
                    # 添加 DDL 到任务输出
                    if 'ddl' not in task_dict and hasattr(task, 'ddl'):
                        task_dict['ddl'] = getattr(task, 'ddl')
                    result_dict['tasks'][str(node_id)] = task_dict
                else:
                    result_dict['tasks'][str(node_id)] = {
                        'id': getattr(task, 'id', node_id),
                        'task_size': getattr(task, 'task_size', 0),
                        'cycles_per_bit': getattr(task, 'cycles_per_bit', 0),
                        'trans_bit_rate': getattr(task, 'trans_bit_rate', 0),
                        'src_name': sanitize_src_name(getattr(task, 'src_name', '')),
                        'task_name': getattr(task, 'task_name', ''),
                        'service_category': normalize_service_category(
                            getattr(task, 'service_category', '')
                        ),
                        'ddl': getattr(task, 'ddl', -1),
                    }

        if result_dict.get('node_attributes'):
            for attrs in result_dict['node_attributes'].values():
                if isinstance(attrs, dict) and 'service_category' in attrs:
                    attrs['service_category'] = normalize_service_category(
                        attrs['service_category']
                    )

        return result_dict
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'DAGResult':
        '''Reconstruct a DAGResult instance from a dictionary.'''
        result_data = data.copy()

        if 'node_attributes' in result_data and result_data['node_attributes']:
            normalized_attrs: Dict[Union[int, str], Dict[str, str]] = {}
            for key, attrs in result_data['node_attributes'].items():
                normalized_attrs[key] = dict(attrs)
                if isinstance(attrs, dict) and 'service_category' in attrs:
                    normalized_attrs[key]['service_category'] = normalize_service_category(
                        attrs['service_category']
                    )
            result_data['node_attributes'] = normalized_attrs

        if 'tasks' in result_data and result_data['tasks']:
            tasks = {}
            for node_id_str, task_data in result_data['tasks'].items():
                try:
                    if isinstance(node_id_str, str) and node_id_str.isdigit():
                        node_id = int(node_id_str)
                    else:
                        node_id = node_id_str
                except Exception:
                    node_id = node_id_str

                raw_id = task_data.get('id', node_id)
                task = Task(
                    id=raw_id,
                    task_size=task_data.get('task_size', 0),
                    cycles_per_bit=task_data.get('cycles_per_bit', 0),
                    trans_bit_rate=task_data.get('trans_bit_rate', 0),
                    src_name=sanitize_src_name(task_data.get('src_name', '')),
                    ddl=task_data.get('ddl', -1),
                    task_name=task_data.get('task_name', ''),
                    service_category=normalize_service_category(
                        task_data.get('service_category', '')
                    ),
                )
                tasks[node_id] = task

            result_data['tasks'] = tasks

        return cls(**result_data)


class DAGGenerator:
    """Encapsulated DAG generator class"""

    def __init__(self, config: Optional[DAGConfig] = None):
        """
        初始化DAG生成器

        Args:
            config: DAG配置对象，如果为None则使用默认配置
        """
        self.config = config if config is not None else DAGConfig()
        self._last_result: Optional[DAGResult] = None
        # 用于批量唯一性控制的签名缓存（仅在 ensure_unique=True 时使用）
        self._seen_signatures: Set[Tuple] = set()

    def generate_dag(self, mode: str = 'default', *, ensure_unique: bool = False,
                     max_unique_attempts: int = 100, src_name: str = 'n0', **kwargs) -> DAGResult:
        """
        生成DAG结构

        Args:
            mode: 生成模式，'default'使用指定参数，'random'使用随机参数
            ensure_unique: 是否在当前生成器实例范围内保证结构唯一（通过拒绝采样）。
            max_unique_attempts: 当 ensure_unique=True 时，最多重试次数。
            src_name: 工作流任务的统一源节点名称，范围通常为 n0-n11
            **kwargs: 可以覆盖配置的参数

        Returns:
            DAGResult: 包含DAG结构信息的结果对象
        """
        src_name = sanitize_src_name(src_name)
        attempts = 0
        # 为整个DAG工作流生成统一的时间戳
        workflow_generation_time = datetime.now().isoformat()
        
        while True:
            attempts += 1
            # 更新配置（默认模式保持固定参数，随机模式随机化）
            config = self._update_config(mode, **kwargs)

            # 生成DAG结构
            edges, in_degree, out_degree, position = self._generate_dag_structure(config)
            
            # 生成节点属性并为每个节点分配服务类别
            node_attributes, service_catalog = self._assign_service_categories(config)

            if not (isinstance(GlobalParameter.DDL, (tuple, list)) and len(GlobalParameter.DDL) == 2):
                raise TypeError(f"GlobalParameter.DDL must be a (min,max) tuple/list, got: {GlobalParameter.DDL!r}")
            APP_DDL = random.randint(*GlobalParameter.DDL)

            # 生成Task对象，传入统一的src_name和generation_time
            tasks = self._generate_tasks(
                config,
                src_name,
                workflow_generation_time,
                service_catalog,
                APP_DDL
            )

            # 创建结果对象
            result = DAGResult(
                edges=edges,
                in_degree=in_degree,
                out_degree=out_degree,
                position=position,
                node_attributes=node_attributes,
                tasks=tasks,
                config_snapshot=asdict(config),
                ddl = APP_DDL# 保存配置快照
            )

            if ensure_unique:
                sig = self._edge_signature(result.edges)
                if sig in self._seen_signatures:
                    if attempts >= max_unique_attempts:
                        raise AssertionError("无法在重试上限内生成唯一的DAG结构，请增大 max_unique_attempts 或调整参数范围。")
                    # 继续重试
                    continue
                # 记录为已生成
                self._seen_signatures.add(sig)

            self._last_result = result
            return result

    def generate_workflow(self, mode: str = 'default', **kwargs) -> DAGResult:
        """该版本仅保留结构生成；不支持工作流属性。"""
        raise NotImplementedError("该版本仅保留结构生成；子任务属性（持续时间/资源）暂未提供。")

    def plot_dag(self, result: Optional[DAGResult] = None,
                 save_path: Optional[str] = None, show: bool = False, 
                 show_service_categories: bool = True) -> None:
        """
        绘制DAG图

        Args:
            result: DAG结果对象，如果为None则使用最后生成的结果
            save_path: 保存路径，如果为None则自动生成与DAG数据文件一致的命名
            show: 是否显示图像
            show_service_categories: Whether to display service category information
        """
        if result is None:
            if self._last_result is None:
                raise ValueError("没有可绘制的DAG结果，请先生成DAG")
            result = self._last_result
        
        # 如果没有指定save_path，自动生成与DAG数据文件一致的命名
        if save_path is None:
            dag_id_short = result.dag_id[:8] if result.dag_id else "unknown"
            save_path = f"{dag_id_short}.png"

        g = nx.DiGraph()
        g.add_edges_from(result.edges)

        plt.figure(figsize=(14, 10))
        
        if show_service_categories and hasattr(result, 'node_attributes'):
            service_colors = {
                'A': '#FF6B6B',  # red
                'B': '#4ECDC4',  # cyan
                'C': '#45B7D1',  # blue
                'D': '#96CEB4',  # green
                'E': '#FFEAA7',  # yellow
                'F': '#DDA0DD',  # purple
                'G': '#98D8C8',  # mint
                'H': '#F7DC6F',  # gold
                'I': '#FFB3E6',  # pink
                'J': '#C7CEEA',  # light purple
                'S': '#FFB3BA',  # start
                'X': '#BAFFC9',  # exit
            }

            category_labels = {cat: cat for cat in DEFAULT_SERVICE_CATEGORIES}
            category_labels.update({value: value for value in SPECIAL_NODE_SERVICE_CATEGORIES.values()})

            node_colors = []
            node_labels = {}

            for node in g.nodes():
                if node in result.node_attributes:
                    raw_category = result.node_attributes[node].get('service_category', '')
                    category = normalize_service_category(raw_category)
                    node_colors.append(service_colors.get(category, '#D3D3D3'))

                    if node == 'Start':
                        node_labels[node] = 'Start'
                    elif node == 'Exit':
                        node_labels[node] = 'Exit'
                    else:
                        abbrev = category_labels.get(category, category[:4])
                        node_labels[node] = f"{node}\n{abbrev}"
                else:
                    node_colors.append('#D3D3D3')
                    node_labels[node] = str(node)
            
            # 绘制图形 - 使用改进的边缘连接方式
            # 先绘制边，确保箭头连接到节点边缘而不是中心
            nx.draw_networkx_edges(g, pos=result.position, arrows=True, 
                                 edge_color='gray', arrowsize=20, width=1.5,
                                 arrowstyle='->', connectionstyle='arc3,rad=0',
                                 node_size=1200, min_source_margin=15, min_target_margin=15)
            
            # 再绘制节点，确保节点覆盖在边的上方
            nx.draw_networkx_nodes(g, pos=result.position, node_color=node_colors, 
                                 node_size=1200, alpha=0.8, edgecolors='black', linewidths=1.5)
            
            # 最后绘制标签
            nx.draw_networkx_labels(g, pos=result.position, labels=node_labels,
                                  font_size=8, font_weight='bold')
            
            # 添加图例
            legend_elements = []
            used_categories = set()
            for node_attrs in result.node_attributes.values():
                normalized_category = normalize_service_category(
                    node_attrs.get('service_category')
                )
                if normalized_category not in used_categories and normalized_category in service_colors:
                    from matplotlib.patches import Patch
                    legend_elements.append(Patch(facecolor=service_colors[normalized_category], 
                                               label=normalized_category))
                    used_categories.add(normalized_category)
            
            if legend_elements:
                plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1))
            
            plt.title("Generated DAG with Service Categories")
        else:
            # 使用原始绘制方式 - 改进的边缘连接
            # 先绘制边
            nx.draw_networkx_edges(g, pos=result.position, arrows=True,
                                 edge_color='gray', arrowsize=20, width=1.5,
                                 arrowstyle='->', connectionstyle='arc3,rad=0',
                                 node_size=1000, min_source_margin=15, min_target_margin=15)
            # 再绘制节点
            nx.draw_networkx_nodes(g, pos=result.position, node_color='lightblue', 
                                 node_size=1000, edgecolors='black', linewidths=1.5)
            # 最后绘制标签
            nx.draw_networkx_labels(g, pos=result.position,
                                  font_size=10, font_weight='bold')
            plt.title("Generated DAG")

        plt.tight_layout()
        plt.savefig(save_path, format="PNG", dpi=300, bbox_inches='tight')

        if show:
            plt.show()
        else:
            plt.close()

    def get_successors(self, node: Union[int, str],
                      result: Optional[DAGResult] = None) -> List[Union[int, str]]:
        """
        获取节点的后继节点

        Args:
            node: 节点ID
            result: DAG结果对象

        Returns:
            后继节点列表
        """
        if result is None:
            if self._last_result is None:
                raise ValueError("没有可用的DAG结果")
            result = self._last_result

        if node == 'Exit':
            return []

        successors = []
        for edge in result.edges:
            if edge[0] == node:
                successors.append(edge[1])

        return successors

    def get_predecessors(self, node: Union[int, str],
                        result: Optional[DAGResult] = None) -> List[Union[int, str]]:
        """
        获取节点的前驱节点

        Args:
            node: 节点ID
            result: DAG结果对象

        Returns:
            前驱节点列表
        """
        if result is None:
            if self._last_result is None:
                raise ValueError("没有可用的DAG结果")
            result = self._last_result

        if node == 'Start':
            return []

        predecessors = []
        for edge in result.edges:
            if edge[1] == node:
                predecessors.append(edge[0])

        return predecessors

    def get_all_successors(self, node: Union[int, str],
                          result: Optional[DAGResult] = None) -> List[Union[int, str]]:
        """
        获取节点的所有后继节点（递归）

        Args:
            node: 节点ID
            result: DAG结果对象

        Returns:
            所有后继节点列表
        """
        if result is None:
            if self._last_result is None:
                raise ValueError("没有可用的DAG结果")
            result = self._last_result

        visited = set()
        to_visit = [node]
        all_successors = []

        while to_visit:
            current = to_visit.pop(0)
            if current in visited:
                continue
            visited.add(current)

            successors = self.get_successors(current, result)
            for succ in successors:
                if succ == 'Exit':
                    continue
                if succ not in visited:
                    all_successors.append(succ)
                    to_visit.append(succ)

        return all_successors

    def _update_config(self, mode: str, **kwargs) -> DAGConfig:
        """更新配置参数"""
        config = DAGConfig(**self.config.__dict__)

        # 更新传入的参数（优先级最高）
        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)

        # 随机模式：仅对未通过 kwargs 指定的字段进行随机采样
        if mode != 'default':
            if 'n' not in kwargs:
                config.n = random.choice(config.dag_size_options)
            if 'max_out' not in kwargs:
                config.max_out = random.choice(config.max_out_options)
            if 'alpha' not in kwargs:
                # 从预定义的alpha选项中随机选择
                config.alpha = random.choice(config.alpha_options)
            if 'beta' not in kwargs:
                config.beta = random.choice(config.beta_options)
            # 随机化边密度控制
            if 'edge_density' not in kwargs:
                config.edge_density = round(random.uniform(0.4, 0.8), 2)
            if 'min_edges_per_layer' not in kwargs:
                config.min_edges_per_layer = random.choice([1, 2])

        return config

    def _generate_dag_structure(self, config: DAGConfig) -> Tuple[List, List, List, Dict]:
        """生成DAG结构"""
        # 计算层数和每层节点分布
        length = max(1, math.floor(math.sqrt(config.n) / config.alpha))
        mean_value = config.n / length
        random_num = np.random.normal(loc=mean_value, scale=config.beta, size=(length, 1))

        # 初始化位置和节点分组
        position = {'Start': (0, 4), 'Exit': (10, 4)}
        dag_list: List[List[int]] = []
        generate_num = 0

        # 按层分配节点（第一层强制在 1~3 之间）
        for i in range(length):
            layer_nodes = max(1, math.ceil(abs(random_num[i][0])))
            if i == 0:
                layer_nodes = min(max(1, layer_nodes), 3)
            dag_list.append(list(range(generate_num, generate_num + layer_nodes)))
            generate_num += layer_nodes

        # 调整节点数量以匹配目标
        self._adjust_node_count(dag_list, generate_num, config.n)

        # 再次约束第一层节点在 1~3 之间，必要时在层间移动节点
        self._enforce_first_layer_bounds(dag_list, min_first=1, max_first=3)

        # 约束最后一层节点在 1~3 之间
        self._enforce_last_layer_bounds(dag_list, min_last=1, max_last=3)

        # 再次确认第一层未被后续调整打破限制
        self._enforce_first_layer_bounds(dag_list, min_first=1, max_first=3)

        # 重新分配节点ID和位置（使用当前层数，可能已在约束后发生变化）
        current_length = len(dag_list)
        dag_list_update, position = self._assign_positions(dag_list, position, current_length)

        # 生成边（仅相邻层）
        edges, in_degree, out_degree = self._generate_edges(dag_list_update, config)

        # 确保除第一层外的所有节点均至少有一个前驱（避免后续被 Start 连接）
        self._ensure_non_first_layers_have_pred(dag_list_update, edges, in_degree, out_degree)

        # 确保第一层节点有出边（因为它们不能直接连Exit）
        self._ensure_first_layer_has_successors(dag_list_update, edges, in_degree, out_degree, config)

        # 如果允许，尝试添加跨层连接（不与现有可达关系重复，且不超过出度上限）
        if config.allow_cross_layer and config.cross_layer_prob > 0:
            self._add_cross_layer_connections(
                dag_list_update, edges, in_degree, out_degree, config
            )

        # 添加Start（仅连到第一层）和 Exit 连接
        first_layer_nodes = dag_list_update[0] if dag_list_update else []
        self._add_start_exit_connections(edges, in_degree, out_degree, first_layer_nodes)

        return edges, in_degree, out_degree, position

    def _adjust_node_count(self, dag_list: List[List], generate_num: int, target_n: int):
        """调整节点数量以匹配目标"""
        length = len(dag_list)

        if generate_num < target_n:
            # 需要增加节点
            for _ in range(target_n - generate_num):
                index = random.randrange(0, length)
                next_id = max(max(layer) if layer else -1 for layer in dag_list) + 1
                dag_list[index].append(next_id)
        elif generate_num > target_n:
            # 需要减少节点
            removed = 0
            while removed < generate_num - target_n:
                index = random.randrange(0, length)
                if len(dag_list[index]) > 1:
                    dag_list[index].pop()
                    removed += 1

    def _assign_positions(self, dag_list: List[List], position: Dict, length: int) -> Tuple[List, Dict]:
        """分配节点ID和位置"""
        dag_list_update = []
        dag_num = 1
        max_pos = 0

        for i in range(length):
            current_layer = list(range(dag_num, dag_num + len(dag_list[i])))
            dag_list_update.append(current_layer)
            dag_num += len(current_layer)

            # 设置位置
            pos = 1
            for j in current_layer:
                position[j] = (3 * (i + 1), pos)
                pos += 5
            max_pos = max(max_pos, pos)

        # 更新Start和Exit位置
        position['Start'] = (0, max_pos / 2)
        position['Exit'] = (3 * (length + 1), max_pos / 2)

        return dag_list_update, position

    def _generate_edges(self, dag_list_update: List[List], config: DAGConfig) -> Tuple[List, List, List]:
        """生成边，控制层间边数密度"""
        edges = []
        in_degree = [0] * config.n
        out_degree = [0] * config.n

        for i in range(len(dag_list_update) - 1):
            current_layer = dag_list_update[i]
            next_layer = dag_list_update[i + 1]

            if not current_layer or not next_layer:
                continue

            # 计算本层对的目标边数
            target_edges = self._calculate_target_edges(
                len(current_layer), len(next_layer), config
            )

            # 生成受控的层间连接
            layer_edges = self._generate_controlled_layer_edges(
                current_layer, next_layer, target_edges, config, out_degree
            )

            # 更新边列表和度数
            for u, v in layer_edges:
                edges.append((u, v))
                in_degree[v - 1] += 1
                out_degree[u - 1] += 1

        return edges, in_degree, out_degree

    def _calculate_target_edges(self, current_size: int, next_size: int, config: DAGConfig) -> int:
        """计算层间目标边数"""
        # 基于密度计算理想边数
        max_possible = current_size * next_size
        density_based = int(max_possible * config.edge_density)

        # 确保连通性：至少要有 next_size 条边（每个下层节点一个前驱）
        connectivity_min = next_size

        # 应用约束
        target = max(config.min_edges_per_layer, density_based, connectivity_min)
        if config.max_edges_per_layer:
            target = min(target, config.max_edges_per_layer)

        # 确保不超过物理限制
        max_by_out_degree = current_size * config.max_out
        target = min(target, max_by_out_degree, max_possible)

        return max(connectivity_min, target)  # 至少保证连通性

    def _generate_controlled_layer_edges(self,
                                       current_layer: List[int],
                                       next_layer: List[int],
                                       target_edges: int,
                                       config: DAGConfig,
                                       out_degree: List[int]) -> List[Tuple[int, int]]:
        """生成受控数量的层间边"""
        edges = []
        edge_set = set()

        # 第一步：确保每个下层节点至少有一个前驱（连通性保证）
        for v in next_layer:
            # 选择一个还未达到出度上限的源节点
            available_sources = [u for u in current_layer
                               if out_degree[u - 1] < config.max_out]
            if available_sources:
                u = random.choice(available_sources)
                if (u, v) not in edge_set:
                    edges.append((u, v))
                    edge_set.add((u, v))
                    out_degree[u - 1] += 1  # 临时更新出度计数

        # 第二步：添加额外边直到达到目标数量
        attempts = 0
        max_attempts = target_edges * 3

        while len(edges) < target_edges and attempts < max_attempts:
            attempts += 1

            # 选择还有出度余量的源节点
            available_sources = [u for u in current_layer
                               if out_degree[u - 1] < config.max_out]
            if not available_sources:
                break

            u = random.choice(available_sources)
            v = random.choice(next_layer)

            if (u, v) not in edge_set:
                edges.append((u, v))
                edge_set.add((u, v))
                out_degree[u - 1] += 1  # 临时更新出度计数

        # 恢复出度计数（因为这个函数可能被多次调用）
        for u, v in edges:
            out_degree[u - 1] -= 1

        return edges

    def _add_cross_layer_connections(self,
                                     dag_list_update: List[List],
                                     edges: List[Tuple[Union[int, str], Union[int, str]]],
                                     in_degree: List[int],
                                     out_degree: List[int],
                                     config: DAGConfig) -> None:
        """
        添加跨层连接：仅在层 i 到层 j (j >= i+2) 之间添加。
        约束：
        - 不超过节点最大出度 max_out
        - 不添加已存在可达关系（避免把祖先和后代直接连边）
        - 不重复已有边
        """
        # 构建快速查重集合与邻接表
        edge_set = set(edges)

        def build_adj() -> Dict[int, List[int]]:
            adj: Dict[int, List[int]] = {}
            for u, v in edges:
                if isinstance(u, int) and isinstance(v, int):
                    adj.setdefault(u, []).append(v)
            return adj

        def is_reachable(u: int, v: int, adj: Dict[int, List[int]]) -> bool:
            """判断当前有向图中是否存在从 u 到 v 的路径。"""
            if u == v:
                return True
            visited = set()
            stack = [u]
            while stack:
                x = stack.pop()
                if x in visited:
                    continue
                visited.add(x)
                for y in adj.get(x, []):
                    if y == v:
                        return True
                    if y not in visited:
                        stack.append(y)
            return False

        length = len(dag_list_update)
        if length <= 2:
            return

        # 逐层尝试跨层边的采样
        for i in range(length - 2):
            layer_u = dag_list_update[i]
            for j in range(i + 2, length):  # 跳过相邻层，仅允许跨层
                layer_v = dag_list_update[j]
                if not layer_v:
                    continue

                # 每次从当前边集构建可达性视图，保持一致性
                adj = build_adj()

                for u in layer_u:
                    # 出度已达上限则跳过
                    if out_degree[u - 1] >= config.max_out:
                        continue

                    # 以概率尝试选择一个目标 v
                    if random.random() > config.cross_layer_prob:
                        continue

                    v = random.choice(layer_v)

                    # 规则约束：
                    # 1) 不重复边
                    if (u, v) in edge_set:
                        continue
                    # 2) 不把祖先-后代（已有可达关系）直接相连（双向检查）
                    if is_reachable(u, v, adj) or is_reachable(v, u, adj):
                        continue

                    # 添加边
                    edges.append((u, v))
                    edge_set.add((u, v))
                    out_degree[u - 1] += 1
                    in_degree[v - 1] += 1
                    # 同步更新邻接表，便于后续判断
                    if isinstance(u, int) and isinstance(v, int):
                        adj.setdefault(u, []).append(v)

    def _add_start_exit_connections(self, edges: List,
                                    in_degree: List,
                                    out_degree: List,
                                    first_layer_nodes: List[int]):
        """添加Start和Exit节点的连接（Start 仅连接第一层，第一层节点不直接连接Exit）。"""
        # Start 仅连接到第一层节点
        for node in first_layer_nodes:
            edges.append(('Start', node))
            in_degree[node - 1] += 1

        # 为没有出边的节点添加Exit连接，但排除第一层节点
        first_layer_set = set(first_layer_nodes)
        for node, degree in enumerate(out_degree):
            node_id = node + 1
            if degree == 0 and node_id not in first_layer_set:
                edges.append((node_id, 'Exit'))
                out_degree[node] += 1

    def _enforce_first_layer_bounds(self, dag_list: List[List], min_first: int, max_first: int) -> None:
        """在不改变总节点数的前提下，保证第一层节点数在 [min_first, max_first]。"""
        if not dag_list:
            return
        # 若只有一层且超出上限，则把多余节点拆到后续层
        if len(dag_list) == 1:
            first_size = len(dag_list[0])
            if first_size <= max_first:
                return
            # 至少保留 [min_first, max_first] 之间的大小在第一层，余量放到后续层
            keep = min(max_first, max(min_first, min(first_size - 1, max_first)))
            remain = first_size - keep
            # 把多余的节点移到第二层（保持节点ID不变）
            overflow = dag_list[0][keep:]
            dag_list[0] = dag_list[0][:keep]
            if len(dag_list) == 1:
                dag_list.append([])
            dag_list[1].extend(overflow)
            return
        # 收缩过大的第一层：移动多余节点到后续层（优先移动到第二层，或任一后续层）
        while len(dag_list[0]) > max_first:
            moved = dag_list[0].pop()
            # 选择目标层（从第2层开始，选当前最短的层）
            target_idx = 1
            if len(dag_list) > 2:
                target_idx = 1 + int(np.argmin([len(layer) for layer in dag_list[1:]]))
            dag_list[target_idx].append(moved)

        # 扩张过小的第一层：从后续层挪一个节点过来（仅从长度>1的层取）
        while len(dag_list[0]) < min_first:
            # 寻找可供移动的层
            candidate_idxs = [idx for idx in range(1, len(dag_list)) if len(dag_list[idx]) > 1]
            if candidate_idxs:
                # 从节点最多的层移动一个过来
                from_idx = max(candidate_idxs, key=lambda k: len(dag_list[k]))
                dag_list[0].append(dag_list[from_idx].pop())
            else:
                # 无法满足最小限制则停止（保持总节点数，不强制造节点）
                break

    def _enforce_last_layer_bounds(self, dag_list: List[List], min_last: int, max_last: int) -> None:
        """在不改变总节点数的前提下，保证最后一层节点数在 [min_last, max_last]。"""
        if not dag_list:
            return
        last_idx = len(dag_list) - 1
        # 若只有一层，无法跨层调整
        if last_idx == 0:
            return
        # 收缩过大的最后一层：把多余节点移动到前面的某一层（选择当前最短的层，不是第一层也可）
        while len(dag_list[last_idx]) > max_last:
            moved = dag_list[last_idx].pop()
            # 选择目标层（0..last_idx-1 中长度最短者），避免把第一层挤破上限
            candidates = list(range(0, last_idx))
            # 优先排除第一层当其已达到上限3
            if candidates and len(dag_list[0]) >= 3:
                candidates = [i for i in candidates if i != 0]
            if not candidates:
                # 插入一个新的中间层承接
                dag_list.insert(last_idx, [])
                last_idx += 1
                candidates = [last_idx - 1]
            target_idx = min(candidates, key=lambda k: len(dag_list[k]))
            dag_list[target_idx].append(moved)
        # 扩张过小的最后一层：从前面层挪一个节点来（仅从长度>1的层取）
        while len(dag_list[last_idx]) < min_last:
            candidate_idxs = [idx for idx in range(0, last_idx) if len(dag_list[idx]) > 1]
            if candidate_idxs:
                from_idx = max(candidate_idxs, key=lambda k: len(dag_list[k]))
                dag_list[last_idx].append(dag_list[from_idx].pop())
            else:
                # 无法满足最小限制则停止
                break

    def _ensure_non_first_layers_have_pred(self,
                                           dag_list_update: List[List],
                                           edges: List[Tuple[Union[int, str], Union[int, str]]],
                                           in_degree: List[int],
                                           out_degree: List[int]) -> None:
        """确保除第一层外的所有节点都至少有一个来自上一层的前驱。"""
        if not dag_list_update or len(dag_list_update) < 2:
            return
        edge_set = set(edges)
        for i in range(1, len(dag_list_update)):
            prev_layer = dag_list_update[i - 1]
            cur_layer = dag_list_update[i]
            if not prev_layer:
                continue
            for v in cur_layer:
                if in_degree[v - 1] == 0:
                    # 选择一个上一层节点作为前驱
                    u = random.choice(prev_layer)
                    if (u, v) not in edge_set:
                        edges.append((u, v))
                        edge_set.add((u, v))
                        out_degree[u - 1] += 1
                        in_degree[v - 1] += 1

    def _ensure_first_layer_has_successors(self,
                                           dag_list_update: List[List],
                                           edges: List[Tuple[Union[int, str], Union[int, str]]],
                                           in_degree: List[int],
                                           out_degree: List[int],
                                           config: DAGConfig) -> None:
        """确保第一层节点都至少有一个后继（因为它们不能直接连Exit）。"""
        if not dag_list_update or len(dag_list_update) < 2:
            return

        first_layer = dag_list_update[0]
        next_layer = dag_list_update[1]
        edge_set = set(edges)

        for u in first_layer:
            if out_degree[u - 1] == 0:
                # 第一层节点没有出边，必须给它添加一个到下一层的连接
                if next_layer and out_degree[u - 1] < config.max_out:
                    v = random.choice(next_layer)
                    if (u, v) not in edge_set:
                        edges.append((u, v))
                        edge_set.add((u, v))
                        out_degree[u - 1] += 1
                        in_degree[v - 1] += 1

    def _generate_duration(self, n: int, config: DAGConfig) -> List[int]:
        """占位实现：不提供任务持续时间。"""
        raise NotImplementedError("该版本不生成任务持续时间。")

    def _generate_resource_demand(self, n: int, config: DAGConfig) -> List[Tuple[float, float]]:
        """占位实现：不提供资源需求。"""
        raise NotImplementedError("该版本不生成资源需求。")

    def _assign_service_categories(
        self,
        config: DAGConfig
    ) -> Tuple[Dict[Union[int, str], Dict[str, str]], Dict[Union[int, str], str]]:
        """Assign service categories to each node and return attributes plus a catalog."""
        selected_categories = self._draw_service_categories(config)

        node_attributes: Dict[Union[int, str], Dict[str, str]] = {}
        service_catalog: Dict[Union[int, str], str] = {}

        for node_id, category in enumerate(selected_categories, start=1):
            service_catalog[node_id] = category
            node_attributes[node_id] = {"service_category": category}

        for node_name, category in SPECIAL_NODE_SERVICE_CATEGORIES.items():
            service_catalog[node_name] = category
            node_attributes[node_name] = {"service_category": category}

        return node_attributes, service_catalog

    def _draw_service_categories(self, config: DAGConfig) -> List[str]:
        """Select unique service categories for computational nodes."""
        available = list(config.service_categories)
        if len(available) < config.n:
            raise ValueError(
                f"Cannot assign unique service categories: {config.n} nodes require "
                f"{config.n} categories but only {len(config.service_categories)} available."
            )

        weights = list(config.service_category_weights or [])
        use_weights = (
            bool(weights)
            and len(weights) == len(available)
            and any(weight > 0 for weight in weights)
        )

        selected: List[str] = []
        for _ in range(config.n):
            if use_weights:
                index = random.choices(
                    range(len(available)),
                    weights=weights,
                    k=1,
                )[0]
            else:
                index = random.randrange(len(available))

            chosen = normalize_service_category(available.pop(index))
            selected.append(chosen)

            if use_weights:
                weights.pop(index)

        return selected

    def _build_task(
        self,
        node_id: Union[int, str],
        service_category: str,
        config: DAGConfig,
        src_name: str,
        generation_time: str,
        DDL: int = None,
    ) -> Task:
        """Create a task for a computational node."""
        task_size = self._generate_task_size_by_category(service_category or "", config)
        cycles_per_bit = random.randint(*config.cycles_per_bit_range)
        trans_bit_rate = random.randint(1_000_000, 10_000_000)
        task_name = (
            f"{service_category}_task_{node_id}" if service_category else f"task_{node_id}"
        )

        return Task(
            id=node_id,
            task_size=task_size,
            cycles_per_bit=cycles_per_bit,
            trans_bit_rate=trans_bit_rate,
            src_name=src_name,
            task_name=task_name,
            service_category=service_category or "",
            generation_time=generation_time,
            ddl = DDL,
        )

    def _build_special_task(
        self,
        task_id: str,
        service_category: str,
        generation_time: str,
    ) -> Task:
        """Create the synthetic Start/Exit tasks."""
        return Task(
            id=task_id,
            task_size=0,
            cycles_per_bit=0,
            trans_bit_rate=1_000_000,
            src_name=f"{task_id}_node",
            task_name=f"{task_id}_task",
            service_category=service_category,
            generation_time=generation_time,
        )



    def _generate_tasks(
        self,
        config: DAGConfig,
        src_name: str = 'n0',
        generation_time: str = None,
        service_catalog: Optional[Dict[Union[int, str], str]] = None,
        DDL : int = None,
    ) -> Dict[Union[int, str], Task]:
        """Generate Task objects and keep service categories aligned."""
        src_name = sanitize_src_name(src_name)
        if generation_time is None:
            generation_time = datetime.now().isoformat()

        tasks: Dict[Union[int, str], Task] = {}
        catalog = service_catalog or {}

        for node_id in range(1, config.n + 1):
            category = normalize_service_category(catalog.get(node_id))
            if not category:
                category = normalize_service_category(random.choice(config.service_categories))
            tasks[node_id] = self._build_task(
                node_id=node_id,
                service_category=category,
                config=config,
                src_name=src_name,
                generation_time=generation_time,
                DDL = DDL,
            )

        start_default = SPECIAL_NODE_SERVICE_CATEGORIES['Start']
        start_category = normalize_service_category(catalog.get('Start')) or start_default
        tasks['Start'] = self._build_special_task(
            task_id='start',
            service_category=start_category,
            generation_time=generation_time,
        )

        exit_default = SPECIAL_NODE_SERVICE_CATEGORIES['Exit']
        exit_category = normalize_service_category(catalog.get('Exit')) or exit_default
        tasks['Exit'] = self._build_special_task(
            task_id='exit',
            service_category=exit_category,
            generation_time=generation_time,
        )

        return tasks


    def _generate_task_size_by_category(self, category: str, config: DAGConfig) -> int:
        """
        Generate task size based on service category
        Different categories have different typical workload sizes
        """
        base_min, base_max = config.task_size_range
        return random.randint(base_min, base_max)

    def get_node_service_category(self, node: Union[int, str], 
                                result: Optional[DAGResult] = None) -> str:
        """
        Get node's service category
        
        Args:
            node: 节点ID
            result: DAG结果对象
            
        Returns:
            str: Node's service category
        """
        if result is None:
            if self._last_result is None:
                raise ValueError("没有可用的DAG结果")
            result = self._last_result
            
        if node not in result.node_attributes:
            raise ValueError(f"节点 {node} 不存在")
            
        return result.node_attributes[node]['service_category']

    def get_nodes_by_service_category(self, service_category: str,
                                    result: Optional[DAGResult] = None) -> List[Union[int, str]]:
        """
        Get list of nodes by service category
        
        Args:
            service_category: Service category
            result: DAG结果对象
            
        Returns:
            List: List of nodes with specified service category
        """
        if result is None:
            if self._last_result is None:
                raise ValueError("没有可用的DAG结果")
            result = self._last_result
            
        matching_nodes = []
        for node_id, attributes in result.node_attributes.items():
            if attributes.get('service_category') == service_category:
                matching_nodes.append(node_id)
                
        return matching_nodes

    @staticmethod
    def _edge_signature(edges: List[Tuple[Union[int, str], Union[int, str]]]) -> Tuple:
        """将边列表转换为可比较的结构签名，忽略坐标，仅基于结构。"""
        def norm(n):
            if n == 'Start':
                return (0, 0)
            if n == 'Exit':
                return (2, 0)
            if isinstance(n, int):
                return (1, n)
            return (1, hash(str(n)))

        norm_edges = [(norm(u), norm(v)) for (u, v) in edges]
        norm_edges.sort()
        return tuple(norm_edges)

    @staticmethod
    def check_exit_in_degree_constraint(edges: List[Tuple[Union[int, str], Union[int, str]]],
                                       min_in_degree: int = 1,
                                       max_in_degree: int = None) -> Tuple[bool, int]:
        """
        检查Exit节点的入度是否满足约束

        Args:
            edges: 边列表
            min_in_degree: 最小入度
            max_in_degree: 最大入度（None表示无限制）

        Returns:
            (is_valid, actual_in_degree): 是否满足约束和实际入度
        """
        exit_in_degree = sum(1 for u, v in edges if v == 'Exit')

        is_valid = exit_in_degree >= min_in_degree
        if max_in_degree is not None:
            is_valid = is_valid and exit_in_degree <= max_in_degree

        return is_valid, exit_in_degree

    # ===== Task对象操作方法 =====
    
    def get_task(self, node: Union[int, str], result: Optional[DAGResult] = None) -> Optional[Task]:
        """
        Get Task object for a specific node
        
        Args:
            node: Node ID
            result: DAG result object
            
        Returns:
            Task: Task object for the node, None if not found
        """
        if result is None:
            result = self.last_result
            
        if result is None or result.tasks is None:
            return None
            
        return result.tasks.get(node, None)
    
    def get_tasks_by_category(self, category: str, result: Optional[DAGResult] = None) -> List[Task]:
        """
        Get all Task objects belonging to a specific service category
        
        Args:
            category: Service category
            result: DAG result object
            
        Returns:
            List[Task]: List of Task objects in the specified category
        """
        if result is None:
            result = self.last_result
            
        if result is None or result.tasks is None:
            return []
            
        tasks = []
        for task in result.tasks.values():
            if task.is_category(category):
                tasks.append(task)
                
        return tasks
    
    def get_all_tasks(self, result: Optional[DAGResult] = None) -> Dict[Union[int, str], Task]:
        """
        Get all Task objects in the DAG
        
        Args:
            result: DAG result object
            
        Returns:
            Dict: Dictionary of all Task objects {node_id: Task}
        """
        if result is None:
            result = self.last_result
            
        if result is None or result.tasks is None:
            return {}
            
        return result.tasks.copy()
    
    def get_computational_tasks(self, result: Optional[DAGResult] = None) -> List[Task]:
        """
        Get all computational Task objects (excluding Start and Exit nodes)
        
        Args:
            result: DAG result object
            
        Returns:
            List[Task]: List of computational Task objects
        """
        if result is None:
            result = self.last_result
            
        if result is None or result.tasks is None:
            return []
            
        tasks = []
        for node_id, task in result.tasks.items():
            if node_id not in ['Start', 'Exit'] and task.task_size > 0:
                tasks.append(task)
                
        return tasks
    
    def calculate_dag_metrics_from_tasks(self, result: Optional[DAGResult] = None) -> Dict[str, float]:
        """
        Calculate DAG metrics using Task objects
        
        Args:
            result: DAG result object
            
        Returns:
            Dict: DAG metrics calculated from Task objects
        """
        if result is None:
            result = self.last_result
            
        if result is None or result.tasks is None:
            return {}
            
        computational_tasks = self.get_computational_tasks(result)
        
        if not computational_tasks:
            return {}
            
        total_task_size = sum(task.task_size for task in computational_tasks)
        total_cycles = sum(task.task_size * task.cycles_per_bit for task in computational_tasks)
        total_estimated_time = sum(
            (task.task_size * task.cycles_per_bit) / (2.5e9) 
            for task in computational_tasks
        )
        
        return {
            'num_computational_tasks': len(computational_tasks),
            'total_task_size_bits': total_task_size,
            'total_task_size_kb': total_task_size / (8 * 1024),
            'total_cpu_cycles': total_cycles,
            'total_estimated_exec_time': total_estimated_time,
            'avg_task_size': total_task_size / len(computational_tasks),
            'avg_exec_time': total_estimated_time / len(computational_tasks)
        }
    
    # ===== DAG保存和读取接口 =====
    
    def save_dag(self, result: Optional[DAGResult] = None, 
                 filepath: str = None, format: str = 'json',
                 include_metadata: bool = True) -> str:
        """
        保存DAG数据到文件
        
        Args:
            result: DAG结果对象，如果为None则使用最后生成的结果
            filepath: 保存文件路径，如果为None则自动生成
            format: 保存格式 ('json', 'pickle', 'networkx')
            include_metadata: 是否包含元数据信息
            
        Returns:
            str: 实际保存的文件路径
            
        Raises:
            ValueError: 当没有可保存的DAG数据时
            IOError: 当文件保存失败时
        """
        # 确定要保存的DAG结果
        if result is None:
            if self._last_result is None:
                raise ValueError("没有可保存的DAG数据。请先生成DAG。")
            result = self._last_result
        
        # 确保DAG有元数据
        if include_metadata:
            if result.config_snapshot is None:
                result.config_snapshot = asdict(self.config)
            if not result.metadata:
                result.metadata = {}
            result.metadata.update({
                'format': format,
                'save_time': datetime.now().isoformat(),
                'generator_class': self.__class__.__name__
            })
        
        # 生成文件路径
        if filepath is None:
            dag_id_short = result.dag_id[:8] if result.dag_id else "unknown"
            filepath = f"dag_{dag_id_short}.{format}"
        
        # 确保目录存在
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        
        try:
            if format.lower() == 'json':
                self._save_dag_json(result, filepath, include_metadata)
            elif format.lower() == 'pickle':
                self._save_dag_pickle(result, filepath)
            elif format.lower() == 'networkx':
                self._save_dag_networkx(result, filepath)
            else:
                raise ValueError(f"不支持的保存格式: {format}")
            
            print(f"DAG已保存到: {filepath}")
            return filepath
            
        except Exception as e:
            raise IOError(f"保存DAG失败: {str(e)}")
    
    def _save_dag_json(self, result: DAGResult, filepath: str, include_metadata: bool):
        """保存为JSON格式"""
        data = result.to_dict()
        
        if not include_metadata:
            # 移除元数据字段
            data.pop('config_snapshot', None)
            data.pop('metadata', None)
            data.pop('generation_time', None)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    
    def _save_dag_pickle(self, result: DAGResult, filepath: str):
        """保存为Pickle格式（Python对象序列化）"""
        with open(filepath, 'wb') as f:
            pickle.dump(result, f)
    
    def _save_dag_networkx(self, result: DAGResult, filepath: str):
        """保存为NetworkX图格式"""
        # 创建NetworkX有向图
        G = nx.DiGraph()
        
        # 添加节点
        for i in range(1, len(result.in_degree) + 1):
            node_attrs = result.node_attributes.get(i, {}).copy()
            if result.tasks and i in result.tasks:
                task = result.tasks[i]
                node_attrs.update({
                    'task_size': task.task_size,
                    'cycles_per_bit': task.cycles_per_bit,
                    'task_name': task.task_name
                })
            G.add_node(i, **node_attrs)
        
        # 添加特殊节点
        for special_node in ['Start', 'Exit']:
            if special_node in result.node_attributes:
                G.add_node(special_node, **result.node_attributes[special_node])
        
        # 添加边
        for u, v in result.edges:
            G.add_edge(u, v)
        
        # 保存为GraphML格式（NetworkX支持的XML格式）
        nx.write_graphml(G, filepath)
    
    def load_dag(self, filepath: str, format: str = None) -> DAGResult:
        """
        从文件加载DAG数据
        
        Args:
            filepath: 文件路径
            format: 文件格式，如果为None则从文件扩展名推断
            
        Returns:
            DAGResult: 加载的DAG结果对象
            
        Raises:
            FileNotFoundError: 当文件不存在时
            ValueError: 当文件格式不支持时
            IOError: 当文件读取失败时
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")
        
        # 推断文件格式
        if format is None:
            ext = os.path.splitext(filepath)[1].lower()
            if ext == '.json':
                format = 'json'
            elif ext in ['.pkl', '.pickle']:
                format = 'pickle'
            elif ext in ['.graphml', '.xml']:
                format = 'networkx'
            else:
                raise ValueError(f"无法从文件扩展名推断格式: {ext}")
        
        try:
            if format.lower() == 'json':
                result = self._load_dag_json(filepath)
            elif format.lower() == 'pickle':
                result = self._load_dag_pickle(filepath)
            elif format.lower() == 'networkx':
                result = self._load_dag_networkx(filepath)
            else:
                raise ValueError(f"不支持的加载格式: {format}")
            
            # 更新最后结果
            self._last_result = result
            # print(f"DAG已从 {filepath} 加载")
            return result
            
        except Exception as e:
            raise IOError(f"加载DAG失败: {str(e)}")
    
    def _load_dag_json(self, filepath: str) -> DAGResult:
        """从JSON格式加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return DAGResult.from_dict(data)
    
    def _load_dag_pickle(self, filepath: str) -> DAGResult:
        """从Pickle格式加载"""
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    
    def _load_dag_networkx(self, filepath: str) -> DAGResult:
        """从NetworkX格式加载"""
        # 读取GraphML文件
        G = nx.read_graphml(filepath)
        
        # 重建DAGResult对象
        edges = list(G.edges())
        
        # 识别数值节点
        numeric_nodes = []
        special_nodes = []
        for node in G.nodes():
            try:
                numeric_nodes.append(int(node))
            except ValueError:
                special_nodes.append(node)
        
        if not numeric_nodes:
            raise ValueError("NetworkX图中没有找到数值节点")
        
        max_node = max(numeric_nodes)
        
        # 重建度数信息
        in_degree = [0] * max_node
        out_degree = [0] * max_node
        
        for u, v in edges:
            if isinstance(u, int) and 1 <= u <= max_node:
                out_degree[u - 1] += 1
            if isinstance(v, int) and 1 <= v <= max_node:
                in_degree[v - 1] += 1
        
        # 重建节点属性
        node_attributes = {}
        tasks = {}
        
        for node in G.nodes(data=True):
            node_id, attrs = node
            node_attributes[node_id] = dict(attrs)
            
            # 如果有任务相关属性，重建Task对象
            if 'task_size' in attrs:
                task = Task(
                    id=node_id,
                    task_size=attrs.get('task_size', 0),
                    cycles_per_bit=attrs.get('cycles_per_bit', 0),
                    trans_bit_rate=attrs.get('trans_bit_rate', 1000000),
                    src_name=attrs.get('src_name', f"node{node_id}"),
                    ddl=-1,
                    task_name=attrs.get('task_name', f"task_{node_id}"),
                    service_category=attrs.get('service_category', '')
                )
                tasks[node_id] = task
        
        # 生成位置信息（默认布局）
        pos = nx.spring_layout(G)
        position = {node: (float(pos[node][0]), float(pos[node][1])) for node in pos}
        
        return DAGResult(
            edges=edges,
            in_degree=in_degree,
            out_degree=out_degree,
            position=position,
            node_attributes=node_attributes,
            tasks=tasks if tasks else None
        )
    
    def save_dag_batch(self, results: List[DAGResult], 
                      directory: str = "dag_batch",
                      format: str = 'json',
                      create_index: bool = True) -> List[str]:
        """
        批量保存多个DAG
        
        Args:
            results: DAG结果列表
            directory: 保存目录
            format: 保存格式
            create_index: 是否创建索引文件
            
        Returns:
            List[str]: 保存的文件路径列表
        """
        os.makedirs(directory, exist_ok=True)
        
        saved_files = []
        index_data = []
        
        for i, result in enumerate(results):
            # 生成文件名
            dag_id_short = result.dag_id[:8] if result.dag_id else f"dag_{i:04d}"
            filename = f"{dag_id_short}.{format}"
            filepath = os.path.join(directory, filename)
            
            # 保存DAG
            try:
                actual_path = self.save_dag(result, filepath, format)
                saved_files.append(actual_path)
                
                # 添加到索引
                if create_index:
                    index_entry = {
                        'index': i,
                        'dag_id': result.dag_id,
                        'filename': filename,
                        'generation_time': result.generation_time,
                        'ddl': result.ddl,
                        'num_nodes': len(result.in_degree),
                        'num_edges': len(result.edges),
                        'service_categories': list(set(
                            attrs.get('service_category', '') 
                            for attrs in result.node_attributes.values()
                            if attrs.get('service_category')
                        ))
                    }
                    index_data.append(index_entry)
                    
            except Exception as e:
                print(f"保存第 {i} 个DAG失败: {e}")
        
        # 创建索引文件
        if create_index and index_data:
            index_filepath = os.path.join(directory, "index.json")
            with open(index_filepath, 'w', encoding='utf-8') as f:
                json.dump({
                    'batch_info': {
                        'total_dags': len(index_data),
                        'creation_time': datetime.now().isoformat(),
                        'format': format
                    },
                    'dags': index_data
                }, f, indent=2, ensure_ascii=False)
            
            print(f"索引文件已创建: {index_filepath}")
        
        print(f"批量保存完成: {len(saved_files)}/{len(results)} 个DAG保存成功")
        return saved_files
    
    def load_dag_batch(self, directory: str, 
                      format: str = None,
                      use_index: bool = True) -> List[DAGResult]:
        """
        批量加载多个DAG
        
        Args:
            directory: DAG文件目录
            format: 文件格式，如果为None则自动检测
            use_index: 是否使用索引文件加载
            
        Returns:
            List[DAGResult]: 加载的DAG列表
        """
        if not os.path.exists(directory):
            raise FileNotFoundError(f"目录不存在: {directory}")
        
        results = []
        
        if use_index:
            index_path = os.path.join(directory, "index.json")
            if os.path.exists(index_path):
                with open(index_path, 'r', encoding='utf-8') as f:
                    index_data = json.load(f)
                
                for dag_info in index_data['dags']:
                    filepath = os.path.join(directory, dag_info['filename'])
                    try:
                        result = self.load_dag(filepath, format)
                        results.append(result)
                    except Exception as e:
                        print(f"加载 {dag_info['filename']} 失败: {e}")
                
                print(f"从索引加载完成: {len(results)} 个DAG")
                return results
        
        # 如果没有索引文件或不使用索引，则扫描目录
        file_extensions = {
            'json': ['.json'],
            'pickle': ['.pkl', '.pickle'],
            'networkx': ['.graphml', '.xml']
        }
        
        # 确定要搜索的文件扩展名
        if format:
            extensions = file_extensions.get(format.lower(), [f'.{format}'])
        else:
            extensions = [ext for ext_list in file_extensions.values() for ext in ext_list]
        
        # 扫描文件
        for filename in os.listdir(directory):
            if any(filename.lower().endswith(ext) for ext in extensions):
                filepath = os.path.join(directory, filename)
                try:
                    result = self.load_dag(filepath, format)
                    results.append(result)
                except Exception as e:
                    print(f"加载 {filename} 失败: {e}")
        
        print(f"目录扫描加载完成: {len(results)} 个DAG")
        return results
    
    @property
    def last_result(self) -> Optional[DAGResult]:
        """获取最后生成的DAG结果"""
        return self._last_result


# 使用示例和兼容性函数
def create_dag_generator(n=10, max_out=2, alpha=1.0, beta=1.0) -> DAGGenerator:
    """创建DAG生成器的便捷函数"""
    config = DAGConfig(
    n=n, max_out=max_out, alpha=alpha, beta=beta
    )
    return DAGGenerator(config)


# 保持与原始代码的兼容性
def workflows_generator(mode='default', n=10, max_out=2, alpha=1, beta=1.0):
    """兼容旧接口的占位函数：仅返回结构，任务属性以占位形式提供。

    返回:
        edges, duration_placeholder, demand_placeholder, position
    """
    generator = create_dag_generator(n, max_out, alpha, beta)
    result = generator.generate_dag(mode)
    # 提供占位属性，长度与节点数一致（不包含 Start/Exit）
    node_count = len(result.in_degree)
    duration_placeholder = [None] * node_count
    demand_placeholder = [None] * node_count
    return result.edges, duration_placeholder, demand_placeholder, result.position


if __name__ == "__main__":
    # 使用示例
    # 1. 使用默认配置仅生成结构
    generator = DAGGenerator()
    result = generator.generate_dag()
    print("生成的边:", result.edges[:10], "...")
    print("节点数:", len(result.in_degree))

    # 2. 使用自定义配置
    config = DAGConfig(n=8, max_out=3, alpha=1.5, beta=0.5)
    generator = DAGGenerator(config)
    result = generator.generate_dag()

    # 3. 绘制DAG
    generator.plot_dag(save_path="custom_dag.png")

    # 4. 查询节点关系
    successors = generator.get_successors(1)
    print(f"节点1的后继节点: {successors}")

    all_successors = generator.get_all_successors(1)
    print(f"节点1的所有后继节点: {all_successors}")


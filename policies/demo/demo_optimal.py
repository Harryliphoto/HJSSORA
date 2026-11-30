class OptimalPolicy:
    """最优策略：选择总延迟（传输+计算）最小的节点。"""

    def act(self, env, task, physical_source, candidates, scenario):
        """
        选择具有最低总延迟（传输+计算）的节点。

        Args:
            env (Env): 环境对象
            task (Task): 当前任务
            physical_source (str): 物理源节点名称
            candidates (list[str]): 候选节点列表
            scenario: 场景对象

        Returns:
            str: 选中的节点名称
        """
        best_node = None
        best_cost = float('inf')

        for node_name in candidates:
            node_obj = scenario.get_node(node_name)
            
            # 计算执行时间
            cpu_speed = getattr(node_obj, "max_cpu_freq", 1.0)
            exec_time = (task.task_size * task.cycles_per_bit) / max(cpu_speed, 1e-6)
            
            # 计算传输时间
            try:
                links = scenario.infrastructure.get_shortest_links(physical_source, node_name)
            except Exception:
                trans_time = float("inf")
            else:
                if not links:
                    trans_time = 0.0
                else:
                    trans_time = 0.0
                    for link in links:
                        if isinstance(link, tuple):
                            trans_time += task.task_size / max(task.trans_bit_rate, 1.0)
                        else:
                            bandwidth = getattr(link, "max_bandwidth", max(task.trans_bit_rate, 1.0))
                            latency = getattr(link, "base_latency", 0.0) or 0.0
                            trans_time += (task.task_size / max(bandwidth, 1.0)) + latency
            
            total_cost = exec_time + trans_time

            if total_cost < best_cost:
                best_cost = total_cost
                best_node = node_name

        return best_node if best_node else candidates[0]

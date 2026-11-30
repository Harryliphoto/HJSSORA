import json
import math
import networkx as nx
import os
import random
import simpy
from typing import Optional, Tuple, List, Dict, Any, Generator
import numpy as np
try:
    import torch  # type: ignore
except Exception:  # pragma: no cover
    torch = None

from core.GlobalParameter import GlobalParameter
from core.base_scenario import BaseScenario
from core.link import Link
from core.node import Node
from core.task import Task

__all__ = ["EnvLogger", "Env"]

FLAG_TASK_EXECUTION_DONE = 0
ENERGY_UNIT_CONVERSION = 1e6


def user_defined_info(task: Task) -> dict:
    """Define additional information for completed tasks.

    This function can be customized to include specific metrics or checks relevant to 
    the simulation scenario, such as checking if the task met its deadline.
    """
    total_time = task.trans_time + task.wait_time + task.exe_time
    ddl_ok_val = True
    return {
        "ddl_ok": ddl_ok_val,
        "exe_energy": getattr(task, "exe_energy", -1),
        "trans_energy": getattr(task, "trans_energy", 0.0),
        "total_energy": (getattr(task, "exe_energy", 0.0) if getattr(task, "exe_energy", -1) >= 0 else 0.0)
        + float(getattr(task, "trans_energy", 0.0) or 0.0),
    }


class EnvLogger:
    """Logger for recording simulation events and key information.

    This class is used to capture details about task processing, node status,
    and other relevant events during the simulation run.
    """

    def __init__(self, controller: simpy.Environment, enable_logging: bool = True):
        """
        Initializes the EnvLogger.

        Args:
            controller: The SimPy environment controller.
            enable_logging: A boolean indicating whether logging is enabled.
                            Disabling logging can shorten simulation's wall-clock time.
        """
        self.controller = controller
        self.enable_logging = enable_logging  # Disable logging can speed up simulation
        
        self.task_info: dict = {}  # Records task-related information
        self.node_info: dict = {}  # Records node-related information
        self.task_energy_info: dict = {}  # Records per-task energy metrics

    def log(self, message: str):
        """Log a message with the current simulation timestamp if logging is enabled."""
        if self.enable_logging:
            print(f"[{self.controller.now:.2f}]: {message}")
    
    def append(self, info_type: str, key: str, value: tuple) -> None:
        """Append key information to the logger.

        Args:
            info_type (str): Type of information ('task', 'node', or 'task_energy').
            key (str): Task ID or Node ID.
            value (tuple):
                - For 'task': (status_code, info_list, (src_name, dst_name))
                             status_code: 0 for success, 1 for failure.
                             info_list: List of relevant information (e.g., times, error type).
                             (src_name, dst_name): Tuple of source and destination node names.
                - For 'node': Energy consumption value.
        """
        if info_type not in ['task', 'node', 'task_energy']:
            raise ValueError("info_type must be 'task', 'node', or 'task_energy'")

        if info_type == 'task':
            target_dict = self.task_info
        elif info_type == 'node':
            target_dict = self.node_info
        else:
            target_dict = self.task_energy_info
        target_dict[key] = value

    def reset(self) -> None:
        """Reset the logger by clearing all recorded information."""
        self.task_info.clear()
        self.node_info.clear()
        self.task_energy_info.clear()


class Env:
    """Simulation environment for RayCloudSim.

    This class manages the simulation flow, including task processing, resource allocation, 
    and event logging, based on a given scenario and configuration.
    """

    def __init__(self, scenario: BaseScenario, config_file: str, enable_logging: bool = True):
        """Initializes the simulation environment.

        Args:
            scenario: The BaseScenario object defining the simulation scenario.
            config_file: The path to the JSON configuration file for the environment.
            enable_logging: A boolean indicating whether logging is enabled.
        """
        # Load configuration file
        with open(config_file, 'r') as file:
            self.config = json.load(file)
        self._validate_config()
            
        # Initialize simulation parameters
        self.scenario = scenario
        self.controller = simpy.Environment()  # SimPy environment controller
        self.logger = EnvLogger(self.controller, enable_logging=enable_logging) # Logger
        self.wireless_channel_cfg = self.scenario.get_wireless_channel_cfg()
        # Simulation time slot length (seconds) used for periodic background processes.
        self.time_slot = GlobalParameter.Time_slot

        # Parallel CPU execution toggle (default: enabled unless explicitly disabled)
        self.parallel_cpu_execution = True
        try:
            basic_cfg = self.config.get("Basic", {}) if isinstance(self.config, dict) else {}
            raw_parallel = basic_cfg.get("ParallelCPU", True)
            self.parallel_cpu_execution = self._parse_bool(raw_parallel)
        except Exception:
            self.parallel_cpu_execution = True

        # Wireless bandwidth allocation mode (default: KKT enabled)
        self.use_kkt_bandwidth_allocation = True
        try:
            basic_cfg = self.config.get("Basic", {}) if isinstance(self.config, dict) else {}
            raw_kkt = basic_cfg.get("UseKKTBandwidthAllocation", True)
            self.use_kkt_bandwidth_allocation = self._parse_bool(raw_kkt)
        except Exception:
            self.use_kkt_bandwidth_allocation = True

        # Compute resource allocation mode in parallel CPU execution.
        # Supported values: "equal" (fixed equal share) and "kkt" (low-complexity KKT solver)
        self.compute_allocation_mode = "equal"
        try:
            basic_cfg = self.config.get("Basic", {}) if isinstance(self.config, dict) else {}
            raw_mode = str(basic_cfg.get("ComputeAllocationMode", "equal")).strip().lower()
            if raw_mode in {"equal", "kkt"}:
                self.compute_allocation_mode = raw_mode
        except Exception:
            self.compute_allocation_mode = "equal"

        # KKT solver parameters
        self.kkt_outer_max_iter = 40
        self.kkt_inner_max_iter = 40
        self.kkt_tol = 1e-6
        self.online_kkt_outer_max_iter = 12
        self.online_kkt_inner_max_iter = 10
        self.online_kkt_tol = 1e-4
        self._event_kkt_lambda_by_node: Dict[str, float] = {}
        self.event_driven_cpu_reuse_factor = 1.0

        # Task and state management
        self.active_tasks: dict = {}  # Dictionary to store currently active tasks (id: Task)
        self.done_task_info: list = []  # List to store information of completed tasks

        # SimPy Store to collect information about completed tasks
        self.done_task_collector = simpy.Store(self.controller)
        self.task_count = 0  # Counter for the total number of processed tasks

        # Parallel scheduling bookkeeping: fixed per-slot denominator
        self._slot_task_count_slot_index = 0
        self._slot_offloaded_task_count_by_node: Dict[str, int] = {}
        self._slot_offloaded_tasks_by_node: Dict[str, List[Task]] = {}
        self._pending_arrival_tasks_by_node: Dict[str, List[Task]] = {}
        self._slot_cpu_allocation_fraction_by_node: Dict[str, Dict[str, float]] = {}

        # self.processed_tasks = []  # for debug

        # Reset environment state
        self.reset()

        # Apply parallel CPU execution mode to all nodes
        self.set_parallel_cpu_execution(self.parallel_cpu_execution)

        # Start the process that monitors the done_task_collector
        self.monitor_process = self.controller.process(self._monitor_done_task_collector())

        # Start energy tracking processes for each node
        self.energy_recorders = {
            node.id: self.controller.process(self._track_node_energy(node))
            for node in self.scenario.get_nodes().values()
        }

        # Start visualization frame recorder if enabled
        if self.config['Basic']['VisFrame'] == "on":
            os.makedirs(self.config['VisFrame']['LogInfoPath'], exist_ok=True)
            os.makedirs(self.config['VisFrame']['LogFramesPath'], exist_ok=True)
            self.frame_info: dict = {}
            self.frame_recorder = self.controller.process(self._record_frame_info())

    def _validate_config(self) -> None:
        """Validate configuration to ensure the number of tracked nodes does not exceed the limit."""
        max_nodes = 10
        target_nodes = len(self.config['VisFrame']['TargetNodeList'])
        assert target_nodes <= max_nodes, (
            f"Visualization layout limits tracked nodes to {max_nodes}. Modify layout to extend."
        )

    @staticmethod
    def _parse_bool(value) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return False

    @property
    def now(self) -> float:
        """Get the current simulation time."""
        return self.controller.now

    @property
    def n_active_tasks(self) -> int:
        """Get the number of currently active tasks."""
        return len(self.active_tasks)

    @property
    def infrastructure(self):
        """Get the infrastructure object from the scenario."""
        return self.scenario.infrastructure

    def get_global_max_cpu_freq(self) -> float:
        """Get the maximum CPU frequency across all nodes in the infrastructure.
        
        Returns:
            float: The maximum CPU frequency in Hz.
        """
        nodes = self.infrastructure.get_nodes()
        if not nodes:
            return 1.0
        return max(float(node.max_cpu_freq) for node in nodes.values())

    def get_node_state_features(self, node_name: str) -> Dict[str, float]:
        """Extract state features for a specific node.
        
        Args:
            node_name: The name of the node.
            
        Returns:
            Dict[str, float]: Dictionary with keys 'log_buffer_load', 'cpu_capacity_indicator',
                            and 'exact_queue_time'.
        """
        node = self.infrastructure.get_node(node_name)
        if node is None:
            raise ValueError(f"Node '{node_name}' not found in infrastructure")
        try:
            from core.state_encoding import NodeStateExtractor
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Failed to import core.state_encoding.NodeStateExtractor. "
                "If you don't need RL state encoding, avoid calling get_node_state_features()."
            ) from exc
        global_max_cpu_freq = self.get_global_max_cpu_freq()
        return NodeStateExtractor.get_node_state_features(node, global_max_cpu_freq)

    def get_all_nodes_state_features(
        self,
        as_tensor: bool = False,
        node_names: Optional[List[str]] = None,
        device: Optional[str] = None,
    ):
        """Extract state features for all nodes in the infrastructure.

        By default, this keeps backward compatibility and returns a dict:
            {node_name: {buffer_utilization, cpu_capacity_indicator, exact_queue_time}}

        If as_tensor=True, returns a tuple:
            (node_state_tensor, node_names)

        where node_state_tensor is a torch.FloatTensor of shape [M, 3] in the
        feature order defined by NodeStateExtractor.FEATURE_NAMES.

        Args:
            as_tensor: If True, return (tensor, node_names) instead of dict.
            node_names: Optional explicit node ordering. If None, uses sorted node names.
            device: Optional torch device string, e.g. 'cpu' or 'cuda:0'.
        """
        try:
            from core.state_encoding import NodeStateExtractor
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Failed to import core.state_encoding.NodeStateExtractor. "
                "If you don't need RL state encoding, avoid calling get_all_nodes_state_features()."
            ) from exc

        features_by_node = NodeStateExtractor.get_all_nodes_state_features(self.infrastructure)
        if not as_tensor:
            return features_by_node

        if torch is None:
            raise RuntimeError(
                "PyTorch is required for as_tensor=True, but it failed to import. "
                "Install a working torch build or call with as_tensor=False."
            )

        ordered_names = node_names if node_names is not None else sorted(features_by_node.keys())
        matrix = [
            [
                features_by_node[node_name][feature_name]
                for feature_name in NodeStateExtractor.FEATURE_NAMES
            ]
            for node_name in ordered_names
        ]
        if device is None:
            tensor = torch.tensor(matrix, dtype=torch.float32)
        else:
            tensor = torch.tensor(matrix, dtype=torch.float32, device=device)
        return tensor, list(ordered_names)

    def get_nodes_state_matrix(self, node_names: Optional[List[str]] = None) -> np.ndarray:
        """Get node state features as a numpy matrix.
        
        Args:
            node_names: List of node names to include. If None, uses all nodes in the infrastructure.
                       
        Returns:
            np.ndarray: Array of shape [num_nodes, 3] containing state features in order:
                       [log_buffer_load, cpu_capacity_indicator, exact_queue_time]
        """
        if node_names is None:
            node_names = list(self.infrastructure.get_nodes().keys())
        try:
            from core.state_encoding import NodeStateExtractor
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Failed to import core.state_encoding.NodeStateExtractor. "
                "If you don't need RL state encoding, avoid calling get_nodes_state_matrix()."
            ) from exc
        return NodeStateExtractor.get_nodes_state_matrix(self.infrastructure, node_names)

    def get_nodes_state_matrix_with_names(self, node_names: Optional[List[str]] = None
                                          ) -> Tuple[np.ndarray, List[str]]:
        """Get node state matrix along with the corresponding node names.
        
        Args:
            node_names: List of node names to include. If None, uses all nodes in the infrastructure.
                       
        Returns:
            Tuple[np.ndarray, List[str]]: (state_matrix of shape [num_nodes, 3], node_names_list)
        """
        if node_names is None:
            node_names = list(self.infrastructure.get_nodes().keys())
        state_matrix = self.get_nodes_state_matrix(node_names)
        return state_matrix, node_names

    def print_node_state_features(self) -> None:
        """Print current state features for all nodes (for debugging)."""
        try:
            from core.state_encoding import NodeStateExtractor
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Failed to import core.state_encoding.NodeStateExtractor. "
                "If you don't need RL state encoding, avoid calling print_node_state_features()."
            ) from exc
        NodeStateExtractor.print_state_features(self.infrastructure)

    def status(self, node_name: Optional[str] = None, link_args: Optional[Tuple] = None) -> any:
        """Retrieve the status of a specific node or link from the scenario."""
        return self.scenario.status(node_name, link_args)

    def run(self, until: float):
        """Run the simulation until the specified time.

        Args:
            until: The simulation time to run until.
        """
        self.controller.run(until)

    def process(self, **kwargs):
        """Initiate the processing of a task.

        This method creates a SimPy process for handling a task's transmission
        and execution and schedules it in the simulation environment.

        Args:
            **kwargs: Keyword arguments to be passed to the _process_task method,
                      typically including the 'task' object.
        """
        if self.parallel_cpu_execution:
            dst_name = kwargs.get("dst_name", None)
            task_obj = kwargs.get("task", None)
            if dst_name is not None:
                self._register_offloaded_task_for_current_slot(str(dst_name), task_obj=task_obj)

        # Create a SimPy process for the task
        task_process = self._process_task(**kwargs)
        # Schedule the process in the simulation environment
        self.controller.process(task_process)

    def _process_task(
        self,
        task: Task,
        dst_name: Optional[str] = None,
        cpu_freq: Optional[float] = None,
    ):
        """Handle the transmission and execution of the task.

        This is a generator function that yields SimPy events to simulate
        the passage of time during transmission and execution.

        Args:
            task (Task): The task to execute.
            dst_name (Optional[str]): The destination node name. If None, the task is from 
                                      the waiting queue.
        """
        # Check for duplicate task ID to prevent errors
        if task.id in self.active_tasks.keys():
            # If task ID is already in active tasks, it's a duplicate
            self.task_count += 1 # Increment task count for the failed task
            self.logger.append(
                info_type='task',
                key=task.id,
                value=(1, ['DuplicateTaskIdError'], (task.src_name, dst_name))
            )
            log_info = f"**DuplicateTaskIdError: Task {{{task.id}}}** " \
                       f"new task (name {{{task.task_name}}}) with a " \
                       f"duplicate task id {{{task.id}}}."
            self.logger.log(log_info) # Log the error message
            raise AssertionError(('DuplicateTaskIdError', log_info, task.id)) # Raise assertion error

        # Determine if the task is from the waiting queue
        flag_reactive = dst_name is None

        # Get the destination node
        dst = task.dst if flag_reactive else self.scenario.get_node(dst_name)

        try:
            if not flag_reactive:
                self.logger.log(f"Task {{{task.id}}} generated in Node {{{task.src_name}}}")

                # Record per-slot wireless traffic demand for KKT bandwidth allocation.
                try:
                    src_node = self.scenario.get_node(task.src_name)
                    if getattr(src_node, "flag_only_wireless", False):
                        self._update_wireless_slot_transmission_info(src_node, task.task_size)
                except Exception:
                    pass

                if dst_name != task.src_name:
                    # Handle task transmission
                    yield from self._handle_task_transmission(task, dst_name)
                else:
                    task.trans_time = 0  # No transmission needed

            # Execute the task on the node
            yield from self._handle_task_execution(task, dst, flag_reactive, cpu_freq=cpu_freq)
        except Exception:
            if self.parallel_cpu_execution and (not flag_reactive) and self._is_compute_node(dst):
                self._unregister_pending_arrival_task(dst, task)
            raise

    def _handle_task_transmission(self, task: Task, dst_name: str):
        """Handle the transmission of the task from its source to the destination node.

        This includes calculating the path, simulating transmission time based on
        bandwidth and latency, and handling potential network errors.

        Args:
            task (Task): The task to transmit.
            dst_name (str): The name of the destination node.

        Yields:
            SimPy timeout events to simulate transmission time.

        Raises:
            EnvironmentError: If transmission fails due to network issues (e.g., no path, 
                              congestion).
        """
        try:
            # Get the shortest path as a list of links between source and destination
            links_in_path = self.scenario.infrastructure.get_shortest_links(
                task.src_name, dst_name)
        except nx.exception.NetworkXNoPath:
            # Handle case where no path exists between the nodes
            self.task_count += 1
            self.logger.append(
                info_type='task',
                key=task.id,
                value=(1, ['NetworkXNoPathError'], (task.src_name, dst_name)),
            )
            log_info = (
                f"**NetworkXNoPathError: Task {{{task.id}}}** "
                f"Node {{{dst_name}}} is inaccessible"
            )
            self.logger.log(log_info)
            raise EnvironmentError(('NetworkXNoPathError', log_info, task.id))
        except EnvironmentError as e:
            message = e.args[0]
            if message[0] == 'IsolatedWirelessNode':
                self.task_count += 1
                self.logger.append(
                    info_type='task', 
                    key=task.id, 
                    value=(1, ['IsolatedWirelessNode'], (task.src_name, dst_name)),
                )
                log_info = f"**IsolatedWirelessNode: Task {{{task.id}}}** Isolated wireless node detected"
                self.logger.log(log_info)
                raise e

        # Calculate transmission time
        task.trans_time = 0
        # Reset transmission energy for this task.
        task.trans_energy = 0.0
        self.logger.log(f"Task {{{task.id}}}: src_node {{{task.src_name}}} --> dest_node {{{dst_name}}}")
        if links_in_path and isinstance(links_in_path[0], tuple):
            duration = yield from self._simulate_wireless_segment(task, links_in_path[0])
            task.trans_time += duration
            links_in_path = links_in_path[1:]

        # Wireless transmission (last hop)
        if links_in_path and isinstance(links_in_path[-1], tuple):
            duration = yield from self._simulate_wireless_segment(task, links_in_path[-1])
            task.trans_time += duration
            links_in_path = links_in_path[:-1]

        # Wired transmission: base latency and multi-hop delay
        for link in links_in_path:
            queue_enter_time = self.now
            yield link.acquire_channel(self.controller)
            queue_delay = self.now - queue_enter_time
            if queue_delay > 0:
                task.trans_time += queue_delay
            src_name = link.src.name
            dst_name = link.dst.name
            wired_rate = link.max_bandwidth if link.max_bandwidth > 0 else max(task.trans_bit_rate, 1.0)
            transmit_time = task.task_size / wired_rate if wired_rate > 0 else 0.0
            hop_latency = link.base_latency or 0.0
            hop_time = transmit_time + hop_latency
            self.logger.log(
                f"Task {{{task.id}}}: [WiredHop] {{{src_name}}} -> {{{dst_name}}}, "
                f"R={wired_rate:.2f}bps, q={queue_delay:.3f}s, t={hop_time:.3f}s"
            )
            try:
                yield self.controller.timeout(hop_time)
                task.trans_time += hop_time
            finally:
                link.release_channel()

        self.logger.log(f"Task {{{task.id}}} arrived Node {{{dst_name}}} with "
                        f"{{{task.trans_time:.2f}}}s")

    def _simulate_wireless_segment(self, task: Task, node_pair: Tuple[str, str]) -> Generator[Any, Any, float]:
        """Simulate a wireless hop defined by a tuple of node names."""
        node_a = self.scenario.get_node(node_pair[0])
        node_b = self.scenario.get_node(node_pair[1])

        if node_a.flag_only_wireless == node_b.flag_only_wireless:
            raise ValueError("Wireless segments must connect exactly one wireless node and one wired node.")

        wireless_node = node_a if node_a.flag_only_wireless else node_b
        access_node = node_b if wireless_node is node_a else node_a

        queue_enter_time = self.now
        yield wireless_node.acquire_channel(self.controller)
        queue_delay = self.now - queue_enter_time
        if queue_delay > 0:
            task.trans_time += queue_delay
        self.logger.log(
            f"Task {{{task.id}}}: [WirelessStart] {{{wireless_node.name}}} ~~> {{{access_node.name}}}, "
            f"q={queue_delay:.3f}s, "
            f"wireless_bandwidth={wireless_node.bandwidth}bps"
        )
        phase_start = self.now
        try:
            yield from self._transmit_over_wireless(task, wireless_node, access_node)
        finally:
            wireless_node.release_channel()

        duration = self.now - phase_start
        if duration <= 0:
            effective_rate = 0.0
        else:
            effective_rate = task.task_size / duration

        self.logger.log(
            f"Task {{{task.id}}}: [WirelessDone] {{{wireless_node.name}}} ~~> {{{access_node.name}}}, "
            f"R={effective_rate:.2f}bps, t={duration:.3f}s"
        )

        return duration

    def _transmit_over_wireless(self, task: Task, wireless_node: Node, access_node: Node):
        """Simulate the wireless data transfer between a wireless node and its access node."""
        cfg = self.wireless_channel_cfg
        alpha = cfg.get("PathLossExponent")
        noise_power_dbm = cfg.get("NoisePower")
        noise_power = GlobalParameter.dbm_to_watt(noise_power_dbm)
        # Use the currently allocated bandwidth for this wireless node if available.
        # This keeps the physical-layer rate consistent with the bandwidth allocator
        # (e.g., KKT/equal sharing) and with the value printed in [WirelessStart].
        bandwidth = float(getattr(wireless_node, "bandwidth", 0.0) or 0.0)
        if bandwidth <= 0:
            bandwidth = cfg.get("SubchannelBandwidth")
        slot_duration = max(cfg.get("SlotDuration"), 1e-9)

        tx_power = getattr(wireless_node, "transmit_power", 0)
        if tx_power <= 0:
            tx_power = getattr(wireless_node, "max_transmit_power", 0)

        if tx_power <= 0 or bandwidth <= 0 or noise_power < 0:
            raise EnvironmentError((
                'InvalidWirelessConfig',
                f"Invalid wireless parameters for node {wireless_node.name}.",
                task.id
            ))

        try:
            distance = wireless_node._calculate_distance(access_node)
        except AttributeError as exc:
            raise EnvironmentError((
                'WirelessDistanceError',
                f"Missing location info for wireless link {wireless_node.name} -> {access_node.name}.",
                task.id
            )) from exc

        distance = max(distance, 1e-9)
        noise_denominator = noise_power if noise_power > 0 else 1e-12

        bits_remaining = task.task_size
        while bits_remaining > 0:
            # 使用缓存的衰落，而不是每次重新采样
            if hasattr(wireless_node, "get_slot_fading"):
                fading_power = wireless_node.get_slot_fading(access_node.name)
            else:
                fading_power = random.expovariate(1.0)  # fallback
            
            channel_gain = (distance ** (-alpha)) * fading_power
            snr = (tx_power * channel_gain) / noise_denominator

            achievable_rate = 0.0
            if snr > 0:
                achievable_rate = bandwidth * math.log2(1.0 + snr)

            if achievable_rate <= 0:
                yield self.controller.timeout(slot_duration)
                # Count energy spent during this slot even if the achievable rate is poor.
                task.trans_energy += float(tx_power) * float(slot_duration)
                continue

            slot_capacity = achievable_rate * slot_duration
            if slot_capacity >= bits_remaining:
                time_needed = bits_remaining / achievable_rate
                yield self.controller.timeout(time_needed)
                task.trans_energy += float(tx_power) * float(time_needed)
                bits_remaining = 0
            else:
                yield self.controller.timeout(slot_duration)
                task.trans_energy += float(tx_power) * float(slot_duration)
                bits_remaining -= slot_capacity

    def _handle_task_execution(self, task: Task, dst, flag_reactive: bool, cpu_freq: Optional[float] = None):
        """Handle the execution of the task on the destination node.

        This includes checking for available CPU resources, handling buffering
        if necessary, simulating execution time, and processing task completion.

        Args:
            task (Task): The task to execute.
            dst: The destination node where the task will be executed.
            flag_reactive (bool): A flag indicating if the task is being reactivated
                                  from a waiting queue (True) or is a newly arrived task (False).

        Yields:
            SimPy timeout events to simulate execution time.

        Raises:
            EnvironmentError: If there is insufficient buffer space to queue the task.
        """
        if self.parallel_cpu_execution and self._is_compute_node(dst):
            explicit_cpu_allocation = False
            provisional_cpu = 0.0
            if cpu_freq is not None:
                try:
                    provisional_cpu = max(0.0, float(cpu_freq))
                    explicit_cpu_allocation = True
                except Exception:
                    provisional_cpu = 0.0
            if provisional_cpu <= 0.0:
                provisional_cpu = max(0.0, self._slot_cpu_frequency_for_task(dst, task))
            if provisional_cpu <= 0.0:
                provisional_cpu = max(1.0, float(getattr(dst, "max_cpu_freq", 0.0) or 0.0))

            setattr(task, "_external_cpu_allocation", explicit_cpu_allocation)
            task.requested_cpu_freq = provisional_cpu
            task.cpu_freq = provisional_cpu

            if flag_reactive:
                task.allocate(self.now)
            else:
                task.allocate(self.now, dst)

            task.start_time = self.now
            self.active_tasks[task.id] = task
            self._unregister_pending_arrival_task(dst, task)
            self._apply_event_driven_cpu_allocation(dst, reason=f"task_start:{task.id}")

            if flag_reactive:
                self.logger.log(f"Task {{{task.id}}} re-actives in Node {{{task.dst_name}}}, "
                                f"waiting {{{task.wait_time:.2f}}}s")
            else:
                self.logger.log(f"Task {{{task.id}}} starts in Node {{{task.dst_name}}} "
                                f"with CPU={task.cpu_freq:.2f}Hz")

            kappa = dst.energy_coefficients.get('exe', 0.0) if getattr(dst, "energy_coefficients", None) else 0.0
            total_cycles = float(task.task_size) * float(task.cycles_per_bit)
            consumed_cycles = 0.0
            exe_energy = 0.0
            epsilon = 1e-9
            slot_len = float(getattr(self, "time_slot", 1.0) or 1.0)

            try:
                self.logger.log(f"Processing Task {{{task.id}}} in {{{task.dst_name}}}")
                while consumed_cycles + epsilon < total_cycles:
                    cpu_now = float(getattr(task, "cpu_freq", 0.0) or 0.0)

                    if slot_len > 0:
                        next_slot_boundary = (math.floor(float(self.now) / slot_len) + 1.0) * slot_len
                        dt_to_slot = max(float(next_slot_boundary - float(self.now)), epsilon)
                    else:
                        dt_to_slot = 1.0

                    if cpu_now <= 0:
                        yield self.controller.timeout(dt_to_slot)
                        continue

                    remain_cycles = max(total_cycles - consumed_cycles, 0.0)
                    time_needed = remain_cycles / cpu_now
                    delta_t = min(time_needed, dt_to_slot)

                    yield self.controller.timeout(delta_t)
                    consumed_cycles += cpu_now * delta_t
                    exe_energy += float(kappa) * (cpu_now ** 3) * float(delta_t)

                task.finish_time = self.now
                task.exe_time = float(task.finish_time - task.start_time)
                task.exe_energy = float(exe_energy)
                self.done_task_collector.put(
                    (task.id,
                     FLAG_TASK_EXECUTION_DONE,
                     [dst.name, user_defined_info(task)])
                )
            except simpy.Interrupt:
                pass
            return

        # Apply requested CPU frequency if provided
        if cpu_freq is not None:
            try:
                task.requested_cpu_freq = float(cpu_freq)
                task.cpu_freq = float(cpu_freq)
            except Exception:
                task.requested_cpu_freq = None

        requested_cpu = float(getattr(task, "cpu_freq", 0.0) or 0.0)
        # Check if CPU is available (binary mode: free or busy)
        if hasattr(dst, "can_reserve_cpu"):
            cpu_available = dst.can_reserve_cpu(requested_cpu)
        else:
            cpu_available = dst.free_cpu_freq > 0

        if not cpu_available:
            try:
                # Task enters waiting queue: clear stale CPU request so that
                # re-activation can re-negotiate CPU with current node state.
                # Otherwise, a tiny historical share may persist and cause
                # extremely long execution time in later slots.
                task.requested_cpu_freq = None
                task.cpu_freq = -1
                if flag_reactive:
                    if task.dst is None:
                        task.allocate(self.now, dst, pre_allocate=True)
                else:
                    task.allocate(self.now, dst, pre_allocate=True)
                dst.append_task(task)
                self.logger.log(f"Task {{{task.id}}} queued in Node {{{task.dst_name}}}")
                return
            except EnvironmentError as e:
                self.task_count += 1
                self.logger.append(
                    info_type='task',
                    key=task.id,
                    value=(1, ['InsufficientBufferError'], (task.src_name, task.dst_name)),
                )
                self.logger.log(e.args[0][1])
                raise e

        # If CPU is free, allocate resources and proceed with execution
        if flag_reactive:
            # If reactive, allocate resources at the current time
            if (task.cpu_freq <= 0) and (task.requested_cpu_freq is not None):
                task.cpu_freq = float(task.requested_cpu_freq)
            task.allocate(self.now)
            self.logger.log(f"Task {{{task.id}}} re-actives in Node {{{task.dst_name}}}, "
                            f"waiting {{{task.wait_time:.2f}}}s")
        else:
            # If not reactive, allocate resources on the destination node
            if (task.cpu_freq <= 0) and (task.requested_cpu_freq is not None):
                task.cpu_freq = float(task.requested_cpu_freq)
            task.allocate(self.now, dst)
            self.logger.log(f"Task {{{task.id}}} starts in Node {{{task.dst_name}}} "
                            f"with CPU={task.cpu_freq:.2f}Hz")

        task.start_time = self.now

        # Add the task to the list of active tasks on the node
        self.active_tasks[task.id] = task
        try:
            # Log the start of execution and yield a timeout for the execution time
            self.logger.log(f"Processing Task {{{task.id}}} in {{{task.dst_name}}}")
            yield self.controller.timeout(task.exe_time)
            cpu_freq = task.cpu_freq if task.cpu_freq and task.cpu_freq > 0 else dst.max_cpu_freq
            kappa = dst.energy_coefficients.get('exe', 0.0) if getattr(dst, "energy_coefficients", None) else 0.0
            task.exe_energy = kappa * (cpu_freq ** 2) * task.cycles_per_bit * task.task_size
            task.finish_time = self.now
            # If execution completes without interruption, put task info in the collector
            self.done_task_collector.put(
                (task.id,
                 FLAG_TASK_EXECUTION_DONE,
                 [dst.name, user_defined_info(task)]))
        except simpy.Interrupt:
            # Handle interruption during execution (e.g., due to environment reset)
            pass

    def _monitor_done_task_collector(self):
        """Monitor the done_task_collector queue to process completed tasks."""
        while True:
            # Wait for the next completed task event.
            item = yield self.done_task_collector.get()

            # Gather any additional completions already queued at this time.
            pending_items = [item]
            while self.done_task_collector.items:
                pending_items.append(self.done_task_collector.items.pop(0))

            for task_id, flag, info in pending_items:
                self.done_task_info.append((self.now, task_id, flag, info))

                if flag == FLAG_TASK_EXECUTION_DONE:
                    # Retrieve the task from active tasks
                    task = self.active_tasks[task_id]
                    dst_node = task.dst

                    # Pop the next task from the destination node's waiting queue
                    waiting_task = None if self.parallel_cpu_execution else task.dst.pop_task()

                    # Log task completion with execution time
                    total_energy = float(getattr(task, "exe_energy", 0.0) or 0.0) + float(getattr(task, "trans_energy", 0.0) or 0.0)
                    self.logger.log(
                        f"Task {{{task_id}}}: Accomplished in "
                        f"Node {{{task.dst_name}}} with execution time "
                        f"{{{task.exe_time:.2f}}}s "
                        f"(start={task.start_time:.2f}s, finish={task.finish_time:.2f}s, "
                        f"exe_energy={task.exe_energy:.2f}J, trans_energy={getattr(task, 'trans_energy', 0.0):.7f}J, "
                        f"total_energy={total_energy:.2f}J)"
                    )

                    # Record task statistics (success, times, node names) in the logger
                    self.logger.append(
                        info_type='task',
                        key=task.id,
                        value=(
                            0,
                            [task.trans_time, task.wait_time, task.exe_time],
                            (task.src_name, task.dst_name),
                        ),
                    )
                    self.logger.append(
                        info_type='task_energy',
                        key=task.id,
                        value=(
                            float(getattr(task, "exe_energy", 0.0) or 0.0),
                            float(getattr(task, "trans_energy", 0.0) or 0.0),
                            float(total_energy),
                        ),
                    )

                    # Update application-level completion metrics if applicable
                    if task.application is not None:
                        app = task.application
                        app.mark_task_completed(
                            task.application_node_id if task.application_node_id is not None else task.id
                        )
                        slot_length = getattr(self, "time_slot", 1.0) or 1.0
                        slot_index = int(task.finish_time / slot_length) if slot_length > 0 else int(task.finish_time)
                        app.record_energy(slot_index, total_energy)
                        slot_start = slot_index * slot_length
                        slot_end = slot_start + slot_length
                        self.logger.log(
                            f"Application {{{app.application_id}}} energy cumulative "
                            f"[{slot_start:.2f}, {slot_end:.2f}) = "
                            f"{app.energy_timeline.get(slot_index, app.total_energy):.2f}J "
                            f"(total={app.total_energy:.2f}J)"
                        )
                        if app.finish_time >= 0 and app.start_time >= 0:
                            self.logger.log(
                                f"Application {{{app.application_id}}} finish_time={app.finish_time:.2f}s "
                                f"(makespan={app.finish_time - app.start_time:.2f}s)"
                            )

                    # Clean up: deallocate resources and remove from active tasks
                    task.deallocate()
                    del self.active_tasks[task_id]
                    if self.parallel_cpu_execution and self._is_compute_node(dst_node):
                        self._apply_event_driven_cpu_allocation(dst_node, reason=f"task_finish:{task_id}")
                    self.task_count += 1

                    # Process waiting tasks if resources allow
                    if waiting_task:
                        # Always try the first waiting task
                        self.process(task=waiting_task)
                        # In parallel mode, try to pull additional tasks if capacity remains
                        if getattr(task.dst, "allow_parallel_execution", False):
                            while True:
                                next_task = task.dst.pop_task()
                                if not next_task:
                                    break
                                req_cpu = float(getattr(next_task, "cpu_freq", 0.0) or 0.0)
                                if hasattr(task.dst, "can_reserve_cpu") and not task.dst.can_reserve_cpu(req_cpu):
                                    try:
                                        task.dst.append_task(next_task)
                                    except Exception:
                                        pass
                                    break
                                self.process(task=next_task)
                else:
                    # Handle invalid task flag with detailed error
                    raise ValueError(f"Invalid flag '{flag}' encountered for task {task_id}")

    def set_parallel_cpu_execution(self, enabled: bool) -> None:
        """Enable or disable parallel CPU execution for all nodes in the scenario."""
        self.parallel_cpu_execution = bool(enabled)
        for node in self.scenario.get_nodes().values():
            if hasattr(node, "set_parallel_execution"):
                node.set_parallel_execution(bool(enabled))

    def _is_compute_node(self, node: Node) -> bool:
        return bool(node is not None and not getattr(node, "flag_only_wireless", False))

    def _current_slot_index(self) -> int:
        slot_len = float(getattr(self, "time_slot", 1.0) or 1.0)
        if slot_len <= 0:
            return int(float(self.now))
        return int(float(self.now) / slot_len)

    def _refresh_slot_task_counters_if_needed(self) -> None:
        current_slot = self._current_slot_index()
        if current_slot == int(self._slot_task_count_slot_index):
            return
        self._slot_task_count_slot_index = int(current_slot)
        self._slot_offloaded_task_count_by_node.clear()
        self._slot_offloaded_tasks_by_node.clear()
        self._slot_cpu_allocation_fraction_by_node.clear()
        for node in self.scenario.get_nodes().values():
            if not self._is_compute_node(node):
                continue
            node.slot_active_baseline_count = len(getattr(node, "active_tasks", []))

    def _register_offloaded_task_for_current_slot(self, dst_name: str, task_obj: Optional[Task] = None) -> None:
        self._refresh_slot_task_counters_if_needed()
        try:
            dst_node = self.scenario.get_node(dst_name)
        except Exception:
            return
        if not self._is_compute_node(dst_node):
            return
        key = str(dst_node.name)
        self._slot_offloaded_task_count_by_node[key] = int(self._slot_offloaded_task_count_by_node.get(key, 0)) + 1
        if isinstance(task_obj, Task):
            self._slot_offloaded_tasks_by_node.setdefault(key, []).append(task_obj)
            pending_tasks = self._pending_arrival_tasks_by_node.setdefault(key, [])
            task_key = str(getattr(task_obj, "id", id(task_obj)))
            if all(str(getattr(existing, "id", id(existing))) != task_key for existing in pending_tasks):
                pending_tasks.append(task_obj)
        self._slot_cpu_allocation_fraction_by_node.pop(key, None)

    def _unregister_pending_arrival_task(self, node: Optional[Node], task_obj: Optional[Task]) -> None:
        if node is None or task_obj is None:
            return
        key = str(getattr(node, "name", ""))
        pending_tasks = self._pending_arrival_tasks_by_node.get(key)
        if not pending_tasks:
            return
        task_key = str(getattr(task_obj, "id", id(task_obj)))
        retained = [
            existing for existing in pending_tasks
            if str(getattr(existing, "id", id(existing))) != task_key
        ]
        if retained:
            self._pending_arrival_tasks_by_node[key] = retained
        else:
            self._pending_arrival_tasks_by_node.pop(key, None)

    def _slot_task_set_for_node(self, node: Node) -> List[Task]:
        key = str(getattr(node, "name", ""))
        baseline_active = list(getattr(node, "active_tasks", []))[: int(getattr(node, "slot_active_baseline_count", 0) or 0)]
        pending_arrival = list(self._pending_arrival_tasks_by_node.get(key, []))
        unique: Dict[str, Task] = {}
        for task in baseline_active + pending_arrival:
            unique[str(getattr(task, "id", id(task)))] = task
        return list(unique.values())

    @staticmethod
    def _task_workload_cycles(task: Task) -> float:
        return max(0.0, float(getattr(task, "task_size", 0.0) or 0.0) * float(getattr(task, "cycles_per_bit", 0.0) or 0.0))

    @staticmethod
    def _kkt_zero_lambda_root(xi: float, zeta: float) -> float:
        eps = 1e-12
        xi = max(float(xi), 0.0)
        zeta = max(float(zeta), 0.0)
        if xi <= eps:
            return 0.0
        if zeta <= eps:
            return 1.0
        return (xi / max(2.0 * zeta, eps)) ** (1.0 / 3.0)

    def _kkt_positive_root(self, xi: float, zeta: float, lam: float, max_iter: int, tol: float) -> float:
        eps = 1e-12
        xi = max(float(xi), 0.0)
        zeta = max(float(zeta), 0.0)
        lam = max(float(lam), 0.0)
        if xi <= eps:
            return 0.0
        if zeta <= eps:
            if lam <= eps:
                return 1.0
            return math.sqrt(xi / max(lam, eps))

        if lam <= eps:
            return self._kkt_zero_lambda_root(xi, zeta)

        def g(value: float) -> float:
            return 2.0 * zeta * (value ** 3) + lam * (value ** 2) - xi

        lo = 0.0
        hi = min(
            math.sqrt(xi / max(lam, eps)),
            self._kkt_zero_lambda_root(xi, zeta),
        )
        hi = max(hi, eps)
        x = hi
        for _ in range(int(max_iter)):
            value = g(x)
            if abs(value) <= tol:
                return max(0.0, x)

            if value >= 0.0:
                hi = min(hi, x)
            else:
                lo = max(lo, x)

            derivative = 6.0 * zeta * (x ** 2) + 2.0 * lam * x
            if derivative > eps:
                candidate = x - (value / derivative)
            else:
                candidate = 0.5 * (lo + hi)

            if (not math.isfinite(candidate)) or candidate <= lo or candidate >= hi:
                candidate = 0.5 * (lo + hi)
            x = candidate
        return max(0.0, 0.5 * (lo + hi))

    def _solve_kkt_allocation_fraction(
        self,
        node: Node,
        tasks: List[Task],
        cpu_capacity: Optional[float] = None,
        online: bool = False,
    ) -> Dict[str, float]:
        if not tasks:
            return {}
        max_cpu = max(float(cpu_capacity if cpu_capacity is not None else getattr(node, "max_cpu_freq", 0.0) or 0.0), 1e-9)
        kappa = float(getattr(node, "energy_coefficients", {}).get("exe", 0.0) or 0.0)
        omega_1 = float(getattr(GlobalParameter, "OMEGA_1", 1.0))
        omega_2 = float(getattr(GlobalParameter, "OMEGA_2", 0.0))
        tol = float(self.online_kkt_tol if online else self.kkt_tol)
        outer_max_iter = int(self.online_kkt_outer_max_iter if online else self.kkt_outer_max_iter)
        inner_max_iter = int(self.online_kkt_inner_max_iter if online else self.kkt_inner_max_iter)
        node_key = str(getattr(node, "name", ""))

        coeffs: List[Tuple[Task, float, float]] = []
        for task in tasks:
            workload = self._task_workload_cycles(task)
            if workload <= 0:
                coeffs.append((task, 0.0, 0.0))
                continue
            xi = (omega_1 * workload) / max_cpu
            zeta = omega_2 * kappa * (max_cpu ** 2) * workload
            coeffs.append((task, xi, zeta))

        if any(zeta <= 0.0 for _, xi, zeta in coeffs if xi > 0.0):
            equal = 1.0 / float(len(tasks))
            return {str(task.id): equal for task in tasks}

        def eval_sum(lam: float, with_grad: bool = False) -> Tuple[float, float, Dict[str, float]]:
            total = 0.0
            grad = 0.0
            values: Dict[str, float] = {}
            for task, xi, zeta in coeffs:
                value = self._kkt_positive_root(xi, zeta, lam, max_iter=inner_max_iter, tol=tol)
                total += value
                values[str(task.id)] = value
                if with_grad and value > 0.0:
                    grad -= value / max(2.0 * (3.0 * zeta * value + lam), 1e-12)
            return total, grad, values

        sum0, _, zero_values = eval_sum(0.0, with_grad=False)
        if sum0 <= 1.0 + tol:
            lam_star = 0.0
            solved_values = zero_values
        else:
            warm_start = max(0.0, float(self._event_kkt_lambda_by_node.get(node_key, 0.0) or 0.0)) if online else 0.0
            lo = 0.0
            hi = max(1.0, warm_start) if warm_start > 0.0 else 1.0
            sum_hi, _, _ = eval_sum(hi, with_grad=False)

            while sum_hi > 1.0 + tol:
                lo = hi
                hi *= 2.0
                if hi > 1e12:
                    break
                sum_hi, _, _ = eval_sum(hi, with_grad=False)

            lam = warm_start if lo < warm_start < hi else 0.5 * (lo + hi)
            solved_values = {}
            for _ in range(outer_max_iter):
                total, grad, values = eval_sum(lam, with_grad=True)
                solved_values = values
                residual = total - 1.0
                if abs(residual) <= tol:
                    break

                if residual > 0.0:
                    lo = lam
                else:
                    hi = lam

                if grad < -1e-12:
                    candidate = lam - (residual / grad)
                else:
                    candidate = 0.5 * (lo + hi)

                if (not math.isfinite(candidate)) or candidate <= lo or candidate >= hi:
                    candidate = 0.5 * (lo + hi)
                lam = candidate

            lam_star = max(lo, min(hi, lam))
            _, _, solved_values = eval_sum(lam_star, with_grad=False)

        if online:
            self._event_kkt_lambda_by_node[node_key] = max(0.0, float(lam_star))

        fractions: Dict[str, float] = {}
        total_fraction = 0.0
        for task, xi, zeta in coeffs:
            value = float(solved_values.get(str(task.id), 0.0) or 0.0)
            if lam_star > 0.0 and str(task.id) not in solved_values:
                value = self._kkt_positive_root(xi, zeta, lam_star, max_iter=inner_max_iter, tol=tol)
            value = max(0.0, min(1.0, float(value)))
            fractions[str(task.id)] = value
            total_fraction += value

        if total_fraction > 1.0 + tol and total_fraction > 0:
            scale = 1.0 / total_fraction
            for key in list(fractions.keys()):
                fractions[key] = fractions[key] * scale
        return fractions

    def _get_slot_cpu_allocation_fraction(self, node: Node) -> Dict[str, float]:
        self._refresh_slot_task_counters_if_needed()
        key = str(getattr(node, "name", ""))
        cached = self._slot_cpu_allocation_fraction_by_node.get(key)
        if cached is not None:
            return cached

        # Slot-level baseline includes currently active tasks at slot start and
        # offloaded tasks that are still expected to arrive at this node.
        tasks = self._slot_task_set_for_node(node)
        if self.compute_allocation_mode == "kkt":
            fractions = self._solve_kkt_allocation_fraction(node, tasks)
        else:
            denominator = max(1, int(len(tasks)))
            equal = 1.0 / float(denominator)
            fractions = {str(task.id): equal for task in tasks}
        self._slot_cpu_allocation_fraction_by_node[key] = fractions
        return fractions

    @staticmethod
    def _task_uses_external_cpu_allocation(task: Task) -> bool:
        return bool(getattr(task, "_external_cpu_allocation", False))

    def _active_cpu_tasks_for_node(self, node: Node) -> List[Task]:
        unique: Dict[str, Task] = {}
        for task in list(getattr(node, "active_tasks", [])):
            unique[str(getattr(task, "id", id(task)))] = task
        return list(unique.values())

    def _event_driven_cpu_fraction_for_tasks(self, node: Node, tasks: List[Task], cpu_capacity: float) -> Dict[str, float]:
        if not tasks:
            return {}

        available_cpu = max(0.0, float(cpu_capacity))
        if available_cpu <= 0.0:
            return {str(getattr(task, "id", id(task))): 0.0 for task in tasks}

        if self.compute_allocation_mode == "kkt":
            return self._solve_kkt_allocation_fraction(node, tasks, cpu_capacity=available_cpu, online=True)

        denominator = max(1, int(len(tasks)))
        equal = 1.0 / float(denominator)
        return {str(getattr(task, "id", id(task))): equal for task in tasks}

    def _slot_cpu_frequency_for_task(self, node: Node, task: Task) -> float:
        fractions = self._get_slot_cpu_allocation_fraction(node)
        frac = float(fractions.get(str(task.id), 0.0) or 0.0)
        return max(0.0, frac * float(getattr(node, "max_cpu_freq", 0.0) or 0.0))

    def _slot_fixed_cpu_share(self, node: Node) -> float:
        self._refresh_slot_task_counters_if_needed()
        baseline_active = int(getattr(node, "slot_active_baseline_count", 0) or 0)
        slot_offloaded = int(self._slot_offloaded_task_count_by_node.get(str(node.name), 0) or 0)
        denominator = baseline_active + slot_offloaded
        if denominator <= 0:
            return 0.0
        return float(node.max_cpu_freq) / float(denominator)

    def _apply_slot_cpu_equal_share(self, node: Node) -> None:
        """Refresh slot baseline and apply event-driven local allocation to active tasks."""
        if not self._is_compute_node(node):
            return

        active_tasks = self._active_cpu_tasks_for_node(node)
        if not active_tasks:
            node.slot_cpu_share = 0.0
            node.free_cpu_freq = float(node.max_cpu_freq)
            return

        self._apply_event_driven_cpu_allocation(node, reason="slot_refresh")

    def _log_cpu_reallocation(
        self,
        node: Node,
        active_tasks: List[Task],
        total_alloc: float,
        reusable_cpu: float,
        fixed_cpu_total: float,
        reason: str,
    ) -> None:
        if not getattr(self.logger, "enable_logging", False):
            return

        allocations = ", ".join(
            f"{task.id}={float(getattr(task, 'cpu_freq', 0.0) or 0.0):.2f}Hz"
            for task in sorted(active_tasks, key=lambda item: str(getattr(item, "id", "")))
        )
        self.logger.log(
            f"[CPURebalance] node={node.name}, reason={reason}, active={len(active_tasks)}, "
            f"fixed_cpu={fixed_cpu_total:.2f}Hz, reusable_cpu={reusable_cpu:.2f}Hz, "
            f"total_alloc={total_alloc:.2f}Hz, free_cpu={float(getattr(node, 'free_cpu_freq', 0.0) or 0.0):.2f}Hz, "
            f"allocations=[{allocations}]"
        )

    def _apply_event_driven_cpu_allocation(self, node: Node, reason: str = "event") -> None:
        if not self._is_compute_node(node):
            return

        active_tasks = self._active_cpu_tasks_for_node(node)
        if not active_tasks:
            node.slot_cpu_share = 0.0
            node.free_cpu_freq = float(node.max_cpu_freq)
            return

        max_cpu = float(getattr(node, "max_cpu_freq", 0.0) or 0.0)
        fixed_tasks: List[Task] = []
        flexible_tasks: List[Task] = []
        fixed_cpu_total = 0.0

        for task in active_tasks:
            if self._task_uses_external_cpu_allocation(task):
                fixed_tasks.append(task)
                fixed_cpu = max(0.0, float(getattr(task, "requested_cpu_freq", 0.0) or 0.0))
                task.cpu_freq = fixed_cpu
                fixed_cpu_total += fixed_cpu
            else:
                flexible_tasks.append(task)

        remaining_cpu = max(0.0, max_cpu - fixed_cpu_total)
        reuse_factor = max(0.0, min(1.0, float(getattr(self, "event_driven_cpu_reuse_factor", 1.0) or 0.0)))
        reusable_cpu = remaining_cpu * reuse_factor
        fractions = self._event_driven_cpu_fraction_for_tasks(node, flexible_tasks, reusable_cpu)

        total_alloc = fixed_cpu_total
        for task in flexible_tasks:
            frac = float(fractions.get(str(task.id), 0.0) or 0.0)
            cpu_freq = max(0.0, frac * reusable_cpu)
            task.cpu_freq = cpu_freq
            task.requested_cpu_freq = cpu_freq
            total_alloc += cpu_freq

        node.slot_cpu_share = total_alloc / float(len(active_tasks)) if active_tasks else 0.0
        node.free_cpu_freq = max(0.0, max_cpu - total_alloc)
        self._log_cpu_reallocation(
            node,
            active_tasks,
            total_alloc=total_alloc,
            reusable_cpu=reusable_cpu,
            fixed_cpu_total=fixed_cpu_total,
            reason=reason,
        )

    def apply_bandwidth_allocations(self, allocations: Dict[str, float]) -> None:
        """Apply bandwidth allocations to WirelessNodes by name."""
        if not allocations:
            return
        for node_name, bw in allocations.items():
            try:
                node = self.scenario.get_node(node_name)
            except Exception:
                continue
            if getattr(node, "flag_only_wireless", False) and hasattr(node, "update_wireless_bandwidth"):
                node.update_wireless_bandwidth(bw)

    def estimate_required_cpu_freq(self, task: Task, slot_duration: float, tx_time: float) -> float:
        """Estimate required CPU frequency to finish within slot_duration.

        Returns a non-negative frequency in Hz, or float('inf') if impossible.
        """
        remaining = float(slot_duration) - float(tx_time)
        if remaining <= 0:
            return float("inf")
        demand = float(task.task_size) * float(task.cycles_per_bit)
        if demand <= 0:
            return 0.0
        return demand / remaining

    def estimate_task_transmission_time(
        self,
        task: Task,
        src_name: str,
        dst_name: str,
        wireless_bandwidth_override: Optional[float] = None,
    ) -> float:
        """Estimate transmission time using deterministic (non-queued) rates.

        Uses average fading (1.0) for wireless segments and max_bandwidth for wired links.
        """
        try:
            links_in_path = self.scenario.infrastructure.get_shortest_links(src_name, dst_name)
        except Exception:
            return float("inf")

        total_time = 0.0
        if links_in_path and isinstance(links_in_path[0], tuple):
            total_time += self._estimate_wireless_segment_time(task, links_in_path[0], wireless_bandwidth_override)
            links_in_path = links_in_path[1:]

        if links_in_path and isinstance(links_in_path[-1], tuple):
            total_time += self._estimate_wireless_segment_time(task, links_in_path[-1], wireless_bandwidth_override)
            links_in_path = links_in_path[:-1]

        for link in links_in_path:
            wired_rate = getattr(link, "max_bandwidth", 0.0) or 0.0
            if wired_rate <= 0:
                wired_rate = max(float(task.trans_bit_rate), 1.0)
            hop_latency = float(getattr(link, "base_latency", 0.0) or 0.0)
            total_time += float(task.task_size) / float(wired_rate) + hop_latency

        return total_time

    def _estimate_wireless_segment_time(
        self,
        task: Task,
        node_pair: Tuple[str, str],
        wireless_bandwidth_override: Optional[float] = None,
    ) -> float:
        node_a = self.scenario.get_node(node_pair[0])
        node_b = self.scenario.get_node(node_pair[1])
        if node_a.flag_only_wireless == node_b.flag_only_wireless:
            return float("inf")

        wireless_node = node_a if node_a.flag_only_wireless else node_b
        access_node = node_b if wireless_node is node_a else node_a

        cfg = self.wireless_channel_cfg
        alpha = cfg.get("PathLossExponent", 2.0)
        noise_power_dbm = cfg.get("NoisePower", -110)
        noise_power = GlobalParameter.dbm_to_watt(noise_power_dbm)

        bandwidth = float(wireless_bandwidth_override or getattr(wireless_node, "bandwidth", 0.0) or 0.0)
        if bandwidth <= 0:
            bandwidth = float(cfg.get("SubchannelBandwidth", 1.0))

        tx_power = getattr(wireless_node, "transmit_power", 0)
        if tx_power <= 0:
            tx_power = getattr(wireless_node, "max_transmit_power", 0)
        if tx_power <= 0 or bandwidth <= 0 or noise_power <= 0:
            return float("inf")

        try:
            distance = wireless_node._calculate_distance(access_node)
        except AttributeError:
            return float("inf")
        distance = max(distance, 1e-9)
        channel_gain = (distance ** (-alpha)) * 1.0
        snr = (tx_power * channel_gain) / noise_power
        achievable_rate = bandwidth * math.log2(1.0 + max(snr, 0.0)) if snr > 0 else 0.0
        if achievable_rate <= 0:
            return float("inf")
        return float(task.task_size) / float(achievable_rate)

    def reset(self):
        """Reset the simulation environment to its initial state.

        This includes interrupting active tasks, clearing task and logger information,
        and resetting the scenario.
        """
        # Interrupt all active tasks to stop their processes
        for task_process in self.active_tasks.values():
            if task_process.is_alive:
                task_process.interrupt()
        self.active_tasks.clear() # Clear the dictionary of active tasks
        self.task_count = 0 # Reset the processed task counter

        # Reset the scenario and the logger
        self.scenario.reset()
        self.logger.reset()
        # Clear the done task collector and the list of completed task info
        self.done_task_collector.items.clear()
        self.done_task_info.clear()
        self._slot_task_count_slot_index = self._current_slot_index()
        self._slot_offloaded_task_count_by_node.clear()
        self._slot_offloaded_tasks_by_node.clear()
        self._pending_arrival_tasks_by_node.clear()
        self._slot_cpu_allocation_fraction_by_node.clear()
        self._event_kkt_lambda_by_node.clear()
        for node in self.scenario.get_nodes().values():
            if self._is_compute_node(node):
                node.slot_active_baseline_count = 0
                node.slot_cpu_share = 0.0

    def close(self):
        """Clean up and finalize the simulation environment.

        This includes logging final energy consumption and CPU frequency metrics,
        and terminating active SimPy processes.
        """
        # Log energy consumption and CPU frequency per clock cycle for each node
        for _, node in self.scenario.get_nodes().items():
            # Append node metrics to the logger
            self.logger.append(
                info_type='node',
                key=node.id,
                value=[
                    node.energy_consumption / node.clock if node.clock > 0 else 0,  # Average energy per cycle
                    node.total_cpu_freq / node.clock if node.clock > 0 else 0       # Average CPU frequency
                ],
            )
        
        # --- Save Visualization Data ---
        # Save frame info to JSON if visualization is enabled
        if self.config['Basic']['VisFrame'] == "on":
            frame_info_json_object = json.dumps(self.frame_info, indent=4)
            with open(f"{self.config['VisFrame']['LogInfoPath']}/frame_info.json", 'w+') as fw:
                fw.write(frame_info_json_object)

        # --- Terminate Processes ---
        # Interrupt the monitoring process
        self.monitor_process.interrupt()

        # Interrupt all active energy recorders and clear the collection
        for p in self.energy_recorders.values():
            if p.is_alive:
                p.interrupt()
        self.energy_recorders.clear()

        # Interrupt frame info recorder if visualization is enabled
        try:
            if self.config['Basic']['VisFrame'] == "on":
                self.frame_recorder.interrupt()
        except RuntimeError as e:
            self.logger.log(e)

        # --- Log Completion ---
        # Record simulation completion
        self.logger.log("Simulation completed!")

    def _track_node_energy(self, node: Node):
        """SimPy process to track a node's energy consumption over time."""
        while True:
            if self.parallel_cpu_execution and self._is_compute_node(node):
                self._refresh_slot_task_counters_if_needed()
                self._apply_slot_cpu_equal_share(node)

            # 每时隙开始时刷新所有接入该节点的无线节点的衰落
            if hasattr(node, "connected_wireless_nodes"):
                for wireless_node in node.connected_wireless_nodes:
                    if hasattr(wireless_node, "refresh_slot_fading"):
                        access_nodes_list = [node] + getattr(wireless_node, "access_dst_nodes", [])
                        wireless_node.refresh_slot_fading(access_nodes_list)
                    # print(f"Refreshed fading for wireless node {wireless_node.name} at time {self.now:.2f}s" f"{wireless_node.current_slot_fading}")

                # Use KKT-based allocation by default; keep equal-share as optional fallback mode.
                if self.use_kkt_bandwidth_allocation:
                    self._optimize_bandwidth_allocation_kkt(node)
                elif hasattr(node, "distribute_bandwidth_to_wireless"):
                    node.distribute_bandwidth_to_wireless()

                # Reset per-slot pending data after allocation so next slot can re-accumulate demand.
                for wireless_node in node.connected_wireless_nodes:
                    wireless_node._slot_pending_data = 0.0
            
            # 更新能耗和CPU频率
            cpu_in_use = node.max_cpu_freq - node.free_cpu_freq
            node.energy_consumption += (node.energy_coefficients['idle'] +
                                        node.energy_coefficients['exe'] * cpu_in_use ** 3) * self.time_slot
            # 累加总CPU频率（按时间加权）
            node.total_cpu_freq += cpu_in_use * self.time_slot
            node.clock += self.time_slot  # 跟踪经过的仿真时间
            # Yield a timeout to simulate the passage of one time slot
            yield self.controller.timeout(self.time_slot)
    
    def _record_frame_info(self):
        """Record simulation frame information at regular intervals."""
        while True:
            # Collect node and edge status at the current time
            nodes = self.scenario.get_nodes()
            self.frame_info[self.now] = {
                'node': {k: item.quantify_cpu_freq() 
                         for k, item in nodes.items()},
                'edge': {str(k): item.quantify_bandwidth() 
                         for k, item in self.scenario.get_links().items()},
                # Per-slot backlog snapshot for ALL nodes (task_buffer length)
                'backlog': {k: int(len(getattr(item.task_buffer, 'task_ids', [])))
                            for k, item in nodes.items()},
            }
            # Include target node details if specified in config
            if len(self.config['VisFrame']['TargetNodeList']) > 0:
                self.frame_info[self.now]['target'] = {
                    item: [
                        self.scenario.get_node(item).active_task_ids[:], 
                        self.scenario.get_node(item).task_buffer.task_ids[:]
                    ]
                    for item in self.config['VisFrame']['TargetNodeList']
                }
            # Wait for the next refresh cycle
            yield self.controller.timeout(self.time_slot)
    
    def avg_node_energy(self, node_name_list: Optional[List[str]] = None) -> float:
        """Calculate the average energy consumption across specified nodes."""
        # Get average energy from the scenario and convert units
        return self.scenario.avg_node_energy(node_name_list)

    def node_energy(self, node_name: str) -> float:
        """Retrieve the energy consumption of a specific node."""
        # Get node energy from the scenario and convert units
        return self.scenario.node_energy(node_name)

    def _reset_wireless_slot_transmission_info(self) -> None:
        """Clear the pending task data amount for all WirelessNodes at the start of a new time slot."""
        for node in self.scenario.get_nodes().values():
            if getattr(node, "flag_only_wireless", False):
                node._slot_pending_data = 0.0

    def _update_wireless_slot_transmission_info(self, wireless_node: Node, task_size: float) -> None:
        """Update the pending task data amount for a WirelessNode after making an offloading decision."""
        if not hasattr(wireless_node, "_slot_pending_data"):
            wireless_node._slot_pending_data = 0.0
        wireless_node._slot_pending_data += float(task_size)

    def _optimize_bandwidth_allocation_kkt(self, node: Node) -> None:
        """Optimize bandwidth allocation for wireless nodes connected to this node using KKT closed-form solution.
        
        Iterates through all WirelessNodes connected to this Node, and calculates optimal bandwidth
        allocation based on each node's pending task data amount, SINR, and transmit power in this time slot.
        """
        wireless_nodes = node.get_connected_wireless_nodes()
        if not wireless_nodes:
            return
        
        # Calculate the KKT numerator for each wireless node
        numerators = []
        for wireless_node in wireless_nodes:
            sinr = self._calculate_sinr_for_wireless(wireless_node, node)
            if sinr <= 0:
                numerators.append((wireless_node, 0.0))
                continue
            
            data_size = self._get_wireless_node_data_size(wireless_node)
            if data_size <= 0:
                numerators.append((wireless_node, 0.0))
                continue
            
            tx_power = getattr(wireless_node, "transmit_power", 0)
            if tx_power <= 0:
                tx_power = getattr(wireless_node, "max_transmit_power", 0)
            
            try:
                numerator = self._compute_kkt_numerator(sinr, data_size, tx_power)
                numerators.append((wireless_node, numerator))
            except (ValueError, ZeroDivisionError):
                numerators.append((wireless_node, 0.0))
        
        # 求和分母
        sum_numerators = sum(num for _, num in numerators)
        if sum_numerators <= 0:
            self._allocate_bandwidth_equally(node, wireless_nodes)
            return
        
        # Allocate bandwidth
        for wireless_node, numerator in numerators:
            if numerator <= 0:
                wireless_node.update_wireless_bandwidth(0.0)
            else:
                b_allocated = (numerator / sum_numerators) * node.bandwidth
                wireless_node.update_wireless_bandwidth(b_allocated)

    def _calculate_sinr_for_wireless(self, wireless_node: Node, access_node: Node) -> float:
        """Calculate the SINR between a wireless node and an access node (based on fading in the current time slot)."""
        cfg = self.wireless_channel_cfg
        alpha = cfg.get("PathLossExponent", 2.0)
        noise_power_dbm = cfg.get("NoisePower", -110)
        noise_power = GlobalParameter.dbm_to_watt(noise_power_dbm)
        
        tx_power = getattr(wireless_node, "transmit_power", 0)
        if tx_power <= 0:
            tx_power = getattr(wireless_node, "max_transmit_power", 0)
        
        if tx_power <= 0 or noise_power <= 0:
            return 0.0
        
        try:
            distance = wireless_node._calculate_distance(access_node)
            distance = max(distance, 1e-9)
        except AttributeError:
            return 0.0
        
        # Get the fading factor for the current time slot
        fading_power = wireless_node.get_slot_fading(access_node.name)
        
        # Calculate channel gain and SINR
        channel_gain = (distance ** (-alpha)) * fading_power
        snr = (tx_power * channel_gain) / noise_power
        return max(snr, 0.0)

    def _get_wireless_node_data_size(self, wireless_node: Node) -> float:
        """Get the amount of data pending transmission for the wireless node in the current time slot (based on offloading decisions).
        
        Prioritize using the data collected in the current time slot.
        """
        if hasattr(wireless_node, "_slot_pending_data") and wireless_node._slot_pending_data > 0:
            return wireless_node._slot_pending_data
        
        return 1.0

    def _compute_kkt_numerator(self, sinr: float, data_size: float, tx_power: float) -> float:
        """Calculate sqrt((ω₁ + ω₂*p_u) * d_u / log₂(1+SINR_u))"""
        if sinr <= 0 or data_size <= 0:
            return 0.0
        
        omega_1 = GlobalParameter.OMEGA_1
        omega_2 = GlobalParameter.OMEGA_2
        
        sinr_log = math.log2(1.0 + sinr)
        if sinr_log <= 0:
            return 0.0
        
        numerator_square = ((omega_1 + omega_2 * tx_power) * data_size) / sinr_log
        
        if numerator_square <= 0:
            return 0.0
        
        return math.sqrt(numerator_square)

    def _allocate_bandwidth_equally(self, node: Node, wireless_nodes: tuple) -> None:
        """When KKT calculation fails, allocate bandwidth equally to all wireless nodes (fallback)."""
        if not wireless_nodes:
            return
        
        share = node.bandwidth / len(wireless_nodes) if len(wireless_nodes) > 0 else 0.0
        for wireless_node in wireless_nodes:
            wireless_node.update_wireless_bandwidth(share)

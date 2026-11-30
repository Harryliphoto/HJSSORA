from collections import deque, namedtuple
from typing import Optional, List, Dict, Tuple, TYPE_CHECKING

from core.utils import Location, cal_dis_haversine, cal_dis_euclidean
from core.GlobalParameter import GlobalParameter

if TYPE_CHECKING:
    from core.task import Task

__all__ = ["Node", "Buffer"]


# Named tuples for buffer and CPU status
BufferStatus = namedtuple("BufferStatus", "free_size, max_size")
CPUStatus = namedtuple("CPUStatus", "free_cpu_freq, max_cpu_freq")


class Node(object):
    """Represents a computing node within the infrastructure graph.

    Nodes can vary in capabilities and represent different types of devices
    or computing resources in a simulated environment.

    Examples of node types:
      - Simple sensors with no processing capabilities.
      - Resource-constrained fog computing nodes.
      - Mobile nodes like cars or smartphones.
      - Data centers with significant computing resources.

    Attributes:
        id (int): The unique identifier for the node.
        name (str): The human-readable name of the node.
        max_cpu_freq (float): The maximum CPU frequency of the node in Hz.
        free_cpu_freq (float): The current available CPU frequency in Hz.
            Note: In the current implementation, this is either 0 (busy) or
            equal to `max_cpu_freq` (idle), supporting one task at a time.
        task_buffer (Buffer): A FIFO buffer for tasks that are waiting to be processed.
            Note: Tasks can be executed directly without being placed in the buffer
            if resources are available.
        location (Optional[Location]): The geographical location of the node.
                                       None if location is not applicable or specified.
        energy_coefficients (Dict[str, float]): A dictionary containing energy consumption
                                                 coefficients for different states.
                                                 Expected keys: 'idle', 'exe'.
        energy_consumption (float): The total energy consumed by the node.
        active_tasks (List[Task]): A list of Task objects currently being processed on the node.
        active_task_ids (List[int]): A list of the IDs of tasks currently being processed.
        flag_only_wireless: Whether the node only supports wireless transmission.
    """

    def __init__(self, id: int, name: str, max_cpu_freq: float,
                 max_buffer_size: Optional[int] = 0, location: Optional[Location] = None,
                 energy_coefficients: Optional[Dict[str, float]] = None,
                 service_cache_capacity: Optional[float] = None,
                 bandwidth: Optional[float] = None):
        """Initializes a Node object with specified attributes.

        Args:
            id: The unique node identifier.
            name: The name of the node.
            max_cpu_freq: The maximum CPU frequency in Hz.
            max_buffer_size: The maximum size of the task buffer in bits. Defaults to 0 (no buffer).
            location: The geographical location of the node. Defaults to None.
            energy_coefficients: A dictionary with energy coefficients for 'idle' and 'exe' states.
                                 Defaults to {'idle': 0., 'exe': 0.}.
        """
        # Initialize node attributes
        self.id = id
        self.name = name
        self.max_cpu_freq = max_cpu_freq
        self.free_cpu_freq = max_cpu_freq  # Updated dynamically when services run

        # Buffer for tasks
        self.task_buffer = Buffer(max_buffer_size)

        # Initialize location and energy attributes
        self.location = location
        self.energy_consumption = 0.0  # Total energy consumption, initialized to 0
        # Set default energy coefficients if none are provided
        self.energy_coefficients = energy_coefficients if energy_coefficients is not None else {'idle': 0., 'exe': 0.}
        
        # Initialize lists to track active tasks
        self.active_tasks: List["Task"] = []
        self.active_task_ids: List[int] = []

        # Parallel execution toggle (default: disabled for backward compatibility)
        self.allow_parallel_execution: bool = False
        self.slot_cpu_share: float = 0.0
        self.slot_active_baseline_count: int = 0

        # Wireless flag and metrics accumulators
        self.flag_only_wireless = False
        self.total_cpu_freq = 0.0
        self.clock = 0

        # Service cache capacity and bandwidth attributes
        self.service_cache_capacity = service_cache_capacity
        self.bandwidth = float(bandwidth) if bandwidth is not None else GlobalParameter.get_wireless_channel().get('SubchannelBandwidth', 0.0)
        self.connected_wireless_nodes: List["Node"] = []
        
        # Pending task data amount for this time slot (used for KKT bandwidth optimization)
        self._slot_pending_data = 0.0
        
        # Service deployment management
        # Dictionary to store deployed services: {service_name: service_size_bits}
        self.deployed_services: Dict[str, float] = {}
        self.used_service_cache = 0.0  # Current usage of service cache in bits

    def __repr__(self):
        return f"{self.name} ({self.free_cpu_freq}/{self.max_cpu_freq})"

    # --- CPU and buffer management -------------------------------------------------

    def append_task(self, task: "Task"):
        """Append a task to the task buffer."""
        self.task_buffer.append(task)

    def pop_task(self, service_id: Optional[str] = None) -> Optional["Task"]:
        """Pop a task from the task buffer (service_id parameter ignored for compatibility)."""
        return self.task_buffer.pop()

    def _calculate_distance(self, another: "Node", type='euclidean') -> float:
        """Calculates the distance between this node and another node.

        Args:
            another: The other Node object.
            type (str): The type of distance calculation ('euclidean' or 'haversine').
                        Defaults to 'euclidean'.

        Returns:
            The calculated distance as a float.

        Raises:
            ValueError: If an unsupported distance type is provided.
            AttributeError: If location is not defined for one or both nodes when
                            calculating distance.
        """
        if self.location is None or another.location is None:
             raise AttributeError("Location is not defined for one or both nodes.")

        if type == 'haversine':
            return cal_dis_haversine(self.location, another.location)
        elif type == 'euclidean':
            return cal_dis_euclidean(self.location, another.location)
        else:
            raise ValueError(f"Unsupported distance type: {type}")

    def status(self) -> Tuple[CPUStatus, BufferStatus]:
        """Returns the current CPU and buffer status of the node."""
        cpu_status = CPUStatus(self.free_cpu_freq, self.max_cpu_freq)
        buffer_status = self.task_buffer.status()
        return cpu_status, buffer_status

    def cpu_utilization(self) -> float:
        """Returns the ratio of used CPU frequency to the maximum CPU frequency."""
        return (self.max_cpu_freq - self.free_cpu_freq) / self.max_cpu_freq

    def buffer_utilization(self) -> float:
        """Returns the ratio of used buffer size to the maximum buffer size."""
        if self.task_buffer.max_size == 0:
            return 0.0
        return (self.task_buffer.max_size - self.task_buffer.free_size) / self.task_buffer.max_size

    def buffer_free_size(self, val=None):
        """Obtain or modify the buffer's free size."""
        if val is None:
            return self.task_buffer.free_size
        self.task_buffer.free_size += val

    def _add_task(self, task: "Task"):
        """Adds a task to the node's active task list and reserves resources.

        This is an internal method used by the allocation process.

        Args:
            task: The Task object to add.
        """
        self._reserve_resource(task)
        self.active_tasks.append(task)
        self.active_task_ids.append(task.id)

    def _remove_task(self, task: "Task"):
        """Removes a task from the node's active task list and releases resources.

        This is an internal method used by the deallocation process.

        Args:
            task: The Task object to remove.
        """
        self._release_resource(task)
        self.active_tasks.remove(task)
        self.active_task_ids.remove(task.id)

    def _reserve_resource(self, task: "Task"):
        """Reserve CPU resources for the task.

        - Single-task mode (default): all-or-nothing reservation.
        - Parallel mode: reserve the requested cpu_freq if provided, otherwise reserve
          the remaining free_cpu_freq.
        """
        if self.allow_parallel_execution:
            requested = float(getattr(task, "cpu_freq", 0.0) or 0.0)
            task.cpu_freq = max(0.0, requested)
            return

        if self.free_cpu_freq > 0:
            task.cpu_freq = self.free_cpu_freq
            self.free_cpu_freq = 0
        else:
            raise ValueError(f"Cannot reserve enough resources on compute node {self}.")

    def _release_resource(self, task: "Task"):
        """Release CPU resources from the task."""
        if self.allow_parallel_execution:
            return

        if self.free_cpu_freq == 0:
            self.free_cpu_freq = self.max_cpu_freq
        else:
            raise ValueError(f"Cannot release resources on compute node {self}.")

    def set_parallel_execution(self, enabled: bool) -> None:
        """Enable or disable parallel execution (resource sharing) on this node."""
        self.allow_parallel_execution = bool(enabled)

    def can_reserve_cpu(self, requested: Optional[float] = None) -> bool:
        """Check if the node can reserve the requested CPU frequency."""
        if self.allow_parallel_execution:
            return True
        return self.free_cpu_freq > 0
    
    def reset(self):
        """Resets the node to its initial state.

        This clears the task buffer, active tasks, resets CPU frequency,
        and energy consumption. Importantly, deployed services are NOT cleared
        because they are static infrastructure configuration and should persist
        across simulation resets.
        """
        self.free_cpu_freq = self.max_cpu_freq
        self.task_buffer.reset()
        self.active_tasks.clear()
        self.active_task_ids.clear()
        self.energy_consumption = 0.0
        self.total_cpu_freq = 0.0
        self.clock = 0
        self.slot_cpu_share = 0.0
        self.slot_active_baseline_count = 0
        # NOTE: deployed_services and used_service_cache are NOT cleared
        # because services are infrastructure configuration, not runtime state

    def quantify_cpu_freq(self) -> float:
        """返回归一化的空闲CPU频率 [0,1]，用于可视化权重。"""
        if self.max_cpu_freq == 0:
            return 0.0
        return self.free_cpu_freq / self.max_cpu_freq

    def register_wireless_node(self, wireless_node: "Node") -> None:
        """记录接入本节点的无线节点。"""
        if wireless_node is None or not getattr(wireless_node, "flag_only_wireless", False):
            return
        if wireless_node not in self.connected_wireless_nodes:
            self.connected_wireless_nodes.append(wireless_node)

    def unregister_wireless_node(self, wireless_node: "Node") -> None:
        """移除已登记的无线节点。"""
        if wireless_node in self.connected_wireless_nodes:
            self.connected_wireless_nodes.remove(wireless_node)

    def get_connected_wireless_nodes(self) -> Tuple["Node", ...]:
        """返回接入本节点的无线节点列表副本。"""
        return tuple(self.connected_wireless_nodes)

    def distribute_bandwidth_to_wireless(self) -> None:
        """均分本节点带宽给接入的无线节点。"""
        if not self.connected_wireless_nodes:
            return
        share = self.bandwidth / len(self.connected_wireless_nodes) if self.bandwidth > 0 else 0.0
        for wireless_node in self.connected_wireless_nodes:
            wireless_node.bandwidth = share

    # ===================== Service Deployment Interfaces =====================
    
    def deploy(self, service_name: str, service_size: float) -> bool:
        """Deploy a service to this node.
        
        Args:
            service_name: Name/identifier of the service to deploy.
            service_size: Size of the service in bits.
            
        Returns:
            True if deployment was successful, False if insufficient cache capacity.
            
        Raises:
            ValueError: If service_name is already deployed on this node.
        """
        if not self.service_cache_capacity or self.service_cache_capacity <= 0:
            # No service cache capacity, cannot deploy
            return False
        
        if service_name in self.deployed_services:
            raise ValueError(f"Service '{service_name}' is already deployed on node {self.name}")
        
        if not self.can_accommodate(service_name, service_size):
            return False
        
        self.deployed_services[service_name] = float(service_size)
        self.used_service_cache += service_size
        return True
    
    def evict(self, service_name: str) -> bool:
        """Evict a service from this node.
        
        Args:
            service_name: Name/identifier of the service to evict.
            
        Returns:
            True if eviction was successful, False if service not found.
        """
        if service_name not in self.deployed_services:
            return False
        
        service_size = self.deployed_services.pop(service_name)
        self.used_service_cache -= service_size
        self.used_service_cache = max(0.0, self.used_service_cache)  # Prevent negative values
        return True
    
    def has_service(self, service_name: str) -> bool:
        """Check if a specific service is deployed on this node.
        
        Args:
            service_name: Name/identifier of the service to check.
            
        Returns:
            True if service is deployed, False otherwise.
        """
        return service_name in self.deployed_services
    
    def can_accommodate(self, service_name: str, service_size: float) -> bool:
        """Check if this node can accommodate a service considering cache constraints.
        
        Suggests whether deploying a service would violate storage constraints.
        
        Args:
            service_name: Name/identifier of the service.
            service_size: Size of the service in bits.
            
        Returns:
            True if the node has enough cache capacity (service not already deployed),
            False if insufficient capacity or service already deployed.
        """
        if not self.service_cache_capacity or self.service_cache_capacity <= 0:
            return False
        
        if service_name in self.deployed_services:
            return False  # Service already deployed
        
        required_space = self.used_service_cache + service_size
        return required_space <= self.service_cache_capacity
    
    def get_deployed_services(self) -> Dict[str, float]:
        """Get a copy of all deployed services on this node.
        
        Returns:
            Dictionary mapping service names to their sizes in bits.
        """
        return dict(self.deployed_services)
    
    def get_service_cache_usage(self) -> Tuple[float, float]:
        """Get current and maximum service cache usage.
        
        Returns:
            Tuple of (used_cache_bits, max_cache_capacity_bits).
        """
        return (self.used_service_cache, self.service_cache_capacity or 0.0)
    
    def get_service_cache_utilization(self) -> float:
        """Get service cache utilization as a percentage (0-100).
        
        Returns:
            Percentage of cache in use, 0.0 if no cache capacity.
        """
        if not self.service_cache_capacity or self.service_cache_capacity <= 0:
            return 0.0
        return (self.used_service_cache / self.service_cache_capacity) * 100.0

class Buffer(object):
    """Represents a FIFO (First-In, First-Out) buffer for managing tasks.

    This buffer is used by nodes to queue tasks when they cannot be processed
    immediately.

    Attributes:
        max_size (int): The maximum capacity of the buffer in bits.
        free_size (int): The current available space in the buffer in bits.
        buffer (deque): A deque (double-ended queue) storing the buffered Task objects.
        task_ids (List[int]): A list of the IDs of the tasks currently in the buffer.
    """

    def __init__(self, max_size: int):
        """Initializes a Buffer object with a specified maximum size."""
        self.max_size = max_size
        self.free_size = max_size

        self.buffer = deque()  # FIFO queue of buffered Task objects
        self.task_ids: List[int] = []  # List of buffered task IDs

    def append(self, task: "Task"):
        """Appends a task to the buffer if enough space is available.

        Args:
            task: The Task object to append to the buffer.

        Raises:
            EnvironmentError: If there is insufficient buffer space for the task.
        """
        if task.task_size <= self.free_size:
            self.free_size -= task.task_size
            self.task_ids.append(task.id)
            self.buffer.append(task)
        else:
            # Raise a custom error indicating insufficient buffer space
            raise EnvironmentError(
                ('InsufficientBufferError',
                 f"**InsufficientBufferError: Task {{{task.id}}}** "
                 f"insufficient buffer in Node {{{task.dst.name}}}", task.id))

    def pop(self) -> Optional["Task"]:
        """Removes and returns the first task from the buffer (FIFO).

        Returns:
            The first Task object in the buffer, or None if the buffer is empty.
        """
        if self.buffer:
            task = self.buffer.popleft()
            self.task_ids.remove(task.id)
            self.free_size += task.task_size
            return task
        return None # Return None explicitly if buffer is empty

    def remove(self, task: "Task") -> bool:
        """Remove a specific task from the buffer irrespective of position."""
        if task.id not in self.task_ids:
            return False
        try:
            self.buffer.remove(task)
        except ValueError:
            return False
        self.task_ids.remove(task.id)
        self.free_size += task.task_size
        return True

    def status(self) -> BufferStatus:
        """Returns the current buffer utilization status."""
        return BufferStatus(self.free_size, self.max_size)

    def reset(self):
        """Resets the buffer to its initial state, clearing all tasks and freeing space."""
        self.free_size = self.max_size
        self.buffer.clear()
        self.task_ids.clear()

    def __len__(self) -> int:
        return len(self.buffer)

class CloudNode(Node):
    """Cloud node providing centralized compute resources.

    Attributes:
        id: Unique node identifier.
        name: Node name.
        max_cpu_freq: Maximum CPU frequency in Hz.
        max_buffer_size: Maximum buffer size in bits.
        location: Optional geographical location.
        energy_coefficients: Optional idle/execution energy coefficients.
    """

    def __init__(self, id: int, name: str,
                 max_cpu_freq: float,
                 max_buffer_size: Optional[int] = 0,
                 location: Optional[Location] = None,
                 energy_coefficients: Optional[Dict[str, float]] = None,
                 service_cache_capacity: Optional[float] = None):
        super().__init__(id, name,
                         max_cpu_freq, max_buffer_size,
                         location, energy_coefficients,
                         service_cache_capacity=service_cache_capacity)
        self.is_cloud = True

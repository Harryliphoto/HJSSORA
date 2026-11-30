import os
import sys
import random

current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

import math
from collections import deque
from typing import Optional, List, Dict

from core.global_config import dbm_to_watt, get_global_section
from core.node import Node
from core.utils import Location


class WirelessNode(Node):
    """Wireless Node where data can only be transmitted wireless.

    Attributes:
        max_cpu_freq: maximum cpu frequency.
        free_cpu_freq: current available cpu frequency.
            Note: At present, free_cpu_freq can be '0' or 'max_cpu_freq', i.e., one task at a time.
        task_buffer: FIFO buffer for queued tasks.
            Note: The buffer is not used for executing tasks; 
            tasks can be executed even when the buffer is zero.
        location: geographical location.
        idle_energy_coef: energy consumption coefficient during idle state.
        exe_energy_coef: energy consumption coefficient during working/computing state.
        tasks: tasks placed in the node.
        energy_consumption: energy consumption since the simulation begins;
            wired nodes do not need to worry about the current device battery level.
        flag_only_wireless: only wireless transmission is allowed.
        max_transmit_power: maximum transmit power.
        transmit_power: transmit power for one data transmission, which is
            necessary for modeling the SINR, SNR, etc.
        radius: wireless accessible range.
        access_dst_nodes: all wireless-accessible nodes, including
            wired/wireless nodes.
        default_dst_node: default (usually the closest) wired node for
            multi-hop communication.
    """
    def __init__(self, id: int, name: str,
                 max_cpu_freq: float,
                 max_buffer_size: Optional[int] = 0,
                 location: Optional[Location] = None,
                 energy_coefficients: Optional[Dict[str, float]] = None,
                 max_transmit_power: Optional[float] = None,
                 radius: Optional[float] = None,
                 service_cache_capacity: Optional[float] = None):
        super().__init__(id, name, 
                         max_cpu_freq, max_buffer_size, 
                         location, 
                         energy_coefficients,
                         service_cache_capacity=service_cache_capacity)

        self.flag_only_wireless = True

        wireless_defaults = get_global_section("wireless_node_defaults")
        default_power_dbm = wireless_defaults.get('MaxTransmitPower')
        default_power_w = dbm_to_watt(default_power_dbm) if default_power_dbm is not None else 0.0
        if max_transmit_power is None:
            max_transmit_power = default_power_w
        if radius is None:
            radius = wireless_defaults.get('Radius', 0.0)

        # static attributes
        self.max_transmit_power = max_transmit_power
        self.radius = radius

        # dynamic attributes
        self.transmit_power = max_transmit_power
        self.access_dst_nodes = []
        self.default_dst_node = None
        self._default_dst_locked = False

        # channel contention management (FIFO)
        self._channel_busy = False
        self._channel_waiters = deque()
        
        # 时隙级衰落缓存：{access_node_name: fading_power}
        self.current_slot_fading: Dict[str, float] = {}

    def __repr__(self):
        return f"{self.name} ({self.free_cpu_freq}/{self.max_cpu_freq}) || " \
               f"{self.max_transmit_power})"

    def update_access_dst_nodes(self, nodes: dict):
        """Update the current wireless-accessible nodes."""
        if self._default_dst_locked:
            return

        del self.access_dst_nodes[:]
        self.default_dst_node = None

        wired_dis = math.inf
        for _, item in nodes.items():
            if item.id == self.id:
                continue
            # Exclude CloudNode from wireless connectivity
            if getattr(item, "is_cloud", False):
                continue
            dis = self._calculate_distance(item)
            if dis < self.radius:
                self.access_dst_nodes.append(item)
                if not item.flag_only_wireless and dis < wired_dis:
                    self.default_dst_node = item
                    wired_dis = dis

    def lock_default_dst_node(self):
        """Lock the current default destination node to avoid future updates."""
        if self.default_dst_node is not None:
            self._default_dst_locked = True

    @property
    def default_dst_locked(self) -> bool:
        return self._default_dst_locked

    def acquire_channel(self, controller):
        """Request exclusive access to the wireless channel (FIFO)."""
        event = controller.event()
        if not self._channel_busy:
            self._channel_busy = True
            event.succeed()
        else:
            self._channel_waiters.append(event)
        return event

    def release_channel(self):
        """Release the wireless channel and wake the next waiting transmission."""
        if self._channel_waiters:
            next_event = self._channel_waiters.popleft()
            next_event.succeed()
        else:
            self._channel_busy = False

    def reset(self):
        super().reset()
        self.transmit_power = self.max_transmit_power
        self._channel_busy = False
        self._channel_waiters.clear()
        self.current_slot_fading.clear()

    def update_wireless_bandwidth(self, bandwidth: Optional[float]) -> None:
        """按需调整无线节点的带宽。"""
        if bandwidth is None:
            return
        try:
            self.bandwidth = max(float(bandwidth), 1)
        except (TypeError, ValueError):
            pass

    def refresh_slot_fading(self, access_nodes: List[Node]) -> None:
        """每时隙开始时刷新与各接入节点的衰落因子。"""
        self.current_slot_fading.clear()
        for node in access_nodes:
            self.current_slot_fading[node.name] = random.expovariate(1.0)

    def get_slot_fading(self, access_node_name: str) -> float:
        """获取本时隙与指定节点的衰落因子，若不存在则返回 1.0。"""
        return self.current_slot_fading.get(access_node_name, 1.0)


class MobileNode(WirelessNode):
    """Mobile Node.

    (1) data can only be transmitted wirelessly.
    (2) dynamic location instead of static location.

    Attributes:
        id: node id, unique.
        name: node name.
        max_cpu_freq: maximum cpu frequency.
        free_cpu_freq: current available cpu frequency.
            Note: At present, free_cpu_freq can be '0' or 'max_cpu_freq', i.e., one task at a time.
        task_buffer: FIFO buffer for queued tasks.
            Note: The buffer is not used for executing tasks; 
            tasks can be executed even when the buffer is zero.
        location: geographical location.
        idle_energy_coef: energy consumption coefficient during idle state.
        exe_energy_coef: energy consumption coefficient during working/computing state.
        tasks: tasks placed in the node.
        energy_consumption: energy consumption since the simulation begins;
            wired nodes do not need to worry about the current device battery level.
        flag_only_wireless: only wireless transmission is allowed.
        max_transmit_power: maximum transmit power.
        radius: wireless accessible range.
        power: current device battery level.
    """

    def __init__(self, id: int, name: str,
                 max_cpu_freq: float,
                 max_buffer_size: Optional[int] = 0,
                 location: Optional[Location] = None,
                 energy_coefficients: Optional[Dict[str, float]] = None,
                 max_transmit_power: Optional[float] = None,
                 radius: Optional[float] = None,
                 service_cache_capacity: Optional[float] = None,
                 power: float = 100):
        super().__init__(id, name, 
                         max_cpu_freq, max_buffer_size, 
                         location,
                         energy_coefficients,
                         max_transmit_power, radius,
                         service_cache_capacity=service_cache_capacity)

        # dynamic attributes
        self.power = power

    def update_location(self, new_loc: Location):
        self.location = new_loc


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

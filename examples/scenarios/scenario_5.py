from core.base_scenario import BaseScenario
from core.GlobalParameter import GlobalParameter
from core.node import Node
from core.utils import Location

from zoo import WirelessNode, MobileNode, CloudNode

class Scenario(BaseScenario):
    """A simple scenario with 4 wired nodes and 3 wireless node."""

    def init_infrastructure_nodes(self):

        for node_info in self.json_nodes:
            node_defaults = self.get_node_defaults()
            wireless_defaults = self.get_wireless_node_defaults()
            energy_coefficients = {
                'idle': node_info.get('IdleEnergyCoef', node_defaults.get('IdleEnergyCoef', 0.0)),
                'exe': node_info.get('ExeEnergyCoef', node_defaults.get('ExeEnergyCoef', 0.0)),
            }
            max_buffer_size = node_info.get('MaxBufferSize', node_defaults.get('MaxBufferSize', 0.0))
            service_capacity_default = (
                wireless_defaults.get('ServiceCacheCapacity')
                if node_info['NodeType'] in {'WirelessNode', 'MobileNode'}
                else node_defaults.get('ServiceCacheCapacity')
            )
            service_capacity = node_info.get('ServiceCacheCapacity', service_capacity_default)

            node_obj = None
            if node_info['NodeType'] == 'Node':
                node_obj = Node(
                    id=node_info['NodeId'],
                    name=node_info['NodeName'],
                    bandwidth= node_info.get('Bandwidth', node_defaults.get('BANDWIDTH_EDGE', 0.0)),
                    max_cpu_freq=node_info['MaxCpuFreq'],
                    max_buffer_size=max_buffer_size,
                    location=Location(node_info['LocX'], node_info['LocY']),
                    energy_coefficients=energy_coefficients,
                    service_cache_capacity=service_capacity,
                )
                print(f"Node {node_obj.name} Cache Capacity: {node_obj.service_cache_capacity}")
            elif node_info['NodeType'] == 'WirelessNode':
                max_transmit_power = wireless_defaults.get('MaxTransmitPower', 0.0)
                if 'MaxTransmitPower' in node_info:
                    max_transmit_power = GlobalParameter.dbm_to_watt(node_info['MaxTransmitPower'])
                radius = node_info.get('Radius', wireless_defaults.get('Radius', 0.0))
                node_obj = WirelessNode(
                    id=node_info['NodeId'],
                    name=node_info['NodeName'],
                    max_cpu_freq=node_info['MaxCpuFreq'],
                    max_buffer_size=max_buffer_size,
                    location=Location(node_info['LocX'], node_info['LocY']),
                    energy_coefficients=energy_coefficients,
                    max_transmit_power=max_transmit_power,
                    radius=radius,
                    service_cache_capacity=service_capacity,
                )
            elif node_info['NodeType'] == 'MobileNode':
                max_transmit_power = wireless_defaults.get('MaxTransmitPower', 0.0)
                if 'MaxTransmitPower' in node_info:
                    max_transmit_power = GlobalParameter.dbm_to_watt(node_info['MaxTransmitPower'])
                radius = node_info.get('Radius', wireless_defaults.get('Radius', 0.0))
                node_obj = MobileNode(
                    id=node_info['NodeId'],
                    name=node_info['NodeName'],
                    max_cpu_freq=node_info['MaxCpuFreq'],
                    max_buffer_size=max_buffer_size,
                    location=Location(node_info['LocX'], node_info['LocY']),
                    energy_coefficients=energy_coefficients,
                    max_transmit_power=max_transmit_power,
                    radius=radius,
                    power=node_info['Power'],
                    service_cache_capacity=service_capacity,
                )
            elif node_info['NodeType'] == 'CloudNode':
                node_obj = CloudNode(
                    id=node_info['NodeId'],
                    name=node_info['NodeName'],
                    max_cpu_freq=node_info['MaxCpuFreq'],
                    max_buffer_size=max_buffer_size,
                    location=Location(node_info['LocX'], node_info['LocY']),
                    energy_coefficients=energy_coefficients,
                    service_cache_capacity=service_capacity,
                )
                print(f"CLoudNode Service Cache Capacity: {node_obj.service_cache_capacity}")

            if node_obj is None:
                raise ValueError(f"Unsupported node type: {node_info['NodeType']}")

            self.infrastructure.add_node(node_obj)
            self.configure_node_services(node_obj, node_info)
            self.node_id2name[node_info['NodeId']] = node_info['NodeName']

        self._register_wireless_connections()

    def _register_wireless_connections(self) -> None:
        """扫描无线节点并在其接入的有线节点上维护 connected_wireless_nodes 列表。"""
        nodes = self.infrastructure.get_nodes()

        for node in nodes.values():
            if hasattr(node, "connected_wireless_nodes"):
                node.connected_wireless_nodes.clear()

        for node in nodes.values():
            if not getattr(node, "flag_only_wireless", False):
                continue
            if hasattr(node, "update_access_dst_nodes"):
                node.update_access_dst_nodes(nodes)
            if hasattr(node, "lock_default_dst_node") and not getattr(node, "default_dst_locked", False):
                node.lock_default_dst_node()
            access_node = getattr(node, "default_dst_node", None)
            if access_node and hasattr(access_node, "register_wireless_node"):
                access_node.register_wireless_node(node)

        for node in nodes.values():
            if hasattr(node, "distribute_bandwidth_to_wireless"):
                node.distribute_bandwidth_to_wireless()

    def status(self, node_name=None, link_args=None):
        return

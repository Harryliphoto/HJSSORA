import json
from abc import ABCMeta, abstractmethod
from typing import Optional, Union, Tuple, List

from core.GlobalParameter import GlobalParameter
from core.infrastructure import Infrastructure
from core.link import Link
from core.node import Node
from core.utils import Location, DataFlow

__all__ = ["BaseScenario"]


class BaseScenario(metaclass=ABCMeta):
    """
    Base class for customized scenarios in the RayCloudSim simulation.

    This class provides the fundamental structure and methods for setting up
    and managing the simulation infrastructure, including nodes and links,
    based on a configuration file.
    """

    def __init__(self, config_file: str):
        """
        Initialize the scenario by loading the configuration file and setting up the infrastructure.

        Args:
            config_file: The path to the JSON configuration file.
        """
        # Load the configuration from the specified file
        self.json_object = self.load_config(config_file)
        # Extract node and edge information from the loaded configuration
        self.json_nodes, self.json_edges = self.json_object['Nodes'], self.json_object['Edges']
        
        # Initialize the infrastructure and a mapping from node ID to node name
        self.infrastructure = Infrastructure()
        self.node_id2name = {}

        # Wireless channel configuration (start from global defaults, then apply scenario overrides)
        global_wireless_cfg = GlobalParameter.get_wireless_channel()
        user_channel_cfg = self.json_object.get('WirelessChannel', {})
        merged_wireless_cfg = global_wireless_cfg.copy()
        merged_wireless_cfg.update(user_channel_cfg)

        default_tx_dbm = merged_wireless_cfg.get("DefaultMaxTransmitPower")
        if default_tx_dbm is not None:
            merged_wireless_cfg["_DefaultMaxTransmitPower_dBm"] = default_tx_dbm
            merged_wireless_cfg["DefaultMaxTransmitPower"] = GlobalParameter.dbm_to_watt(default_tx_dbm)

        self.wireless_channel_cfg = merged_wireless_cfg

        # Node-level defaults (buffer size, energy coefficients, etc.)
        default_node_cfg = {
            "MaxBufferSize": 0.0,
            "IdleEnergyCoef": 0.0,
            "ExeEnergyCoef": 0.0,
        }
        self.node_defaults = default_node_cfg.copy()
        self.node_defaults.update(GlobalParameter.get_node_defaults())

        default_wireless_node_cfg = {
            "MaxTransmitPower": None,
            "Radius": 0.0,
        }
        self.wireless_node_defaults = default_wireless_node_cfg.copy()
        self.wireless_node_defaults.update(GlobalParameter.get_wireless_node_defaults())

        max_transmit_power_dbm = self.wireless_node_defaults.get("MaxTransmitPower")
        self.wireless_node_defaults_dbm = max_transmit_power_dbm
        if max_transmit_power_dbm is not None:
            self.wireless_node_defaults["MaxTransmitPower"] = GlobalParameter.dbm_to_watt(max_transmit_power_dbm)
            self.wireless_node_defaults["MaxTransmitPower_dBm"] = max_transmit_power_dbm
        else:
            self.wireless_node_defaults["MaxTransmitPower"] = 0.0

        # Service caching defaults
        service_defaults = GlobalParameter.get_service_defaults()
        self.default_service_categories = list(service_defaults.get("categories", []))
        raw_sizes = service_defaults.get("sizes", {})
        self.service_sizes: dict = {}
        for key, value in raw_sizes.items():
            try:
                self.service_sizes[str(key)] = float(value)
            except (TypeError, ValueError):
                continue

        # Signal speed and hop delay constants
        self.signal_speed = 2.0e8  # Signal speed in fiber (m/s)
        self.hops_delay = 0.0002 / 30000  # 0.2 ms per 30 km hop delay

        # Initialize the infrastructure with nodes and links based on the configuration
        self.init_infrastructure_nodes()
        self.init_infrastructure_links()

    def load_config(self, config_file: str) -> dict:
        """Load the configuration file and return its content as a JSON object."""
        with open(config_file, 'r') as fr:
            return json.load(fr)

    def init_infrastructure_nodes(self):
        """
        Initialize nodes in the infrastructure based on the loaded configuration.

        This method iterates through the 'Nodes' section of the configuration,
        creates Node objects, and adds them to the infrastructure.
        It also populates the node_id2name mapping.
        """
        for node_info in self.json_nodes:
            # Ensure the node type is 'Node' or handle custom initialization in subclasses
            assert node_info['NodeType'] == 'Node', (
                f"Invalid NodeType {node_info['NodeType']}. "
                "Ensure it is 'Node' or override init_infrastructure_nodes()."
            )

            # Get the location of the node if coordinates are provided
            location = self.get_location(node_info)
            # Create a Node object with information from the configuration
            node_energy_defaults = {
                'idle': self.node_defaults.get('IdleEnergyCoef', 0.0),
                'exe': self.node_defaults.get('ExeEnergyCoef', 0.0),
            }
            service_capacity = node_info.get(
                'ServiceCacheCapacity',
                self.node_defaults.get('ServiceCacheCapacity')
            )
            node_bandwidth = node_info.get(
                'Bandwidth',
                self.node_defaults.get('BANDWIDTH_EDGE', 0.0)
            )
            node = Node(
                id=node_info['NodeId'],
                name=node_info['NodeName'],
                max_cpu_freq=node_info['MaxCpuFreq'],
                max_buffer_size=node_info.get('MaxBufferSize', self.node_defaults.get('MaxBufferSize', 0.0)),
                location=location,
                energy_coefficients={
                    'idle': node_info.get('IdleEnergyCoef', node_energy_defaults['idle']),
                    'exe': node_info.get('ExeEnergyCoef', node_energy_defaults['exe']),
                },
                service_cache_capacity=service_capacity,
                bandwidth=node_bandwidth,
            )

            # Add the created node to the infrastructure
            self.infrastructure.add_node(node)
            self.configure_node_services(node, node_info)
            # Map the node ID to its name for easy lookup
            self.node_id2name[node_info['NodeId']] = node_info['NodeName']

    def get_location(self, node_info: dict) -> Optional[Location]:
        """Return a Location object if coordinates ('LocX', 'LocY') are provided in node_info, 
        otherwise None."""
        if 'LocX' in node_info and 'LocY' in node_info:
            return Location(node_info['LocX'], node_info['LocY'])
        return None

    def configure_node_services(self, node: Node, node_info: dict) -> None:
        """Deploy services to a node based on configuration.
        
        This method configures and deploys services specified in node_info to the node.
        Services are stored in a dictionary on the node object and managed via
        deploy/evict interfaces.
        
        Args:
            node: The Node object to configure services for.
            node_info: Dictionary containing node configuration, including 'Services' key.
        """
        services = node_info.get("Services")
        if services is None:
            services = list(self.default_service_categories)
        elif isinstance(services, str):
            if services.lower() == "all":
                services = list(self.default_service_categories)
            else:
                services = [services]
        
        # Calculate and set service cache capacity for compatibility
        if node.service_cache_capacity is None:
            total_required = sum(self.service_sizes.get(svc, 0.0) for svc in services)
            node.service_cache_capacity = total_required
        
        # Deploy services to the node
        for service_name in services:
            service_size = self.service_sizes.get(service_name, 0.0)
            if service_size > 0:
                # Try to deploy the service
                if not node.deploy(service_name, service_size):
                    # Log warning if deployment fails due to insufficient capacity
                    print(f"Warning: Could not deploy service '{service_name}' ({service_size} MB) "
                          f"on node {node.name} (available cache: "
                          f"{node.service_cache_capacity - node.used_service_cache} MB)")

    def init_infrastructure_links(self):
        """
        Initialize links between nodes in the infrastructure based on the loaded configuration.

        This method iterates through the 'Edges' section of the configuration,
        creates Link objects, and adds them to the infrastructure. It handles
        both unilateral ('SingleLink') and bilateral ('Link') connections.
        """
        nodes = self.infrastructure.get_nodes()

        for edge_info in self.json_edges:
            # Ensure the edge type is valid
            assert edge_info['EdgeType'] in ['Link', 'SingleLink'], (
                f"Invalid EdgeType {edge_info['EdgeType']}. "
                "Ensure it is either 'Link' or 'SingleLink'."
            )
            
            # Get source and destination node IDs and calculate base latency
            src_node_id, dst_node_id = edge_info['SrcNodeID'], edge_info['DstNodeID']
            base_latency = self.calculate_base_latency(edge_info, src_node_id, 
                                                       dst_node_id, nodes)

            # Add links based on the edge type
            if edge_info['EdgeType'] == 'SingleLink':
                self.add_unilateral_link(
                    self.node_id2name[src_node_id],
                    self.node_id2name[dst_node_id],
                    edge_info['Bandwidth'],
                    base_latency
                )
            else:
                self.add_bilateral_links(
                    self.node_id2name[src_node_id],
                    self.node_id2name[dst_node_id],
                    edge_info['Bandwidth'],
                    base_latency
                )

    def calculate_base_latency(self, edge_info: dict, 
                               src_node_id: int, dst_node_id: int, nodes: dict) -> float:
        """
        Calculate the base latency for the link.

        If 'BaseLatency' is provided in the edge information, it is used.
        Otherwise, the base latency is calculated (currently returns 0 if not provided).

        Args:
            edge_info: A dictionary containing the edge's information.

        Returns:
            The base latency for the link.
        """
        if 'BaseLatency' in edge_info:
            return edge_info['BaseLatency']
        
        src_node = nodes[self.node_id2name[src_node_id]]
        dst_node = nodes[self.node_id2name[dst_node_id]]

        if src_node.location and dst_node.location:
            distance = src_node._calculate_distance(dst_node) * 2  # Round trip distance in meters
            return round(distance * (1 / self.signal_speed + self.hops_delay), 3)
        
        return 0

    @abstractmethod
    def status(self, node_name: Optional[str] = None, link_args: Optional[Tuple] = None):
        """
        Abstract method to define the scenario's status.

        Subclasses must implement this method to provide specific status information
        relevant to the scenario.

        Args:
            node_name: Optional name of a specific node to get status for.
            link_args: Optional tuple containing arguments to identify a specific link.

        Returns:
            Scenario-specific status information.
        """
        # Example implementation (can be overridden by subclasses)
        nodes = self.get_nodes()
        links = self.get_links()
        return nodes, links

    def avg_node_energy(self, node_name_list: Optional[List[str]] = None) -> float:
        """
        Calculate the average energy consumption of specified nodes.

        Args:
            node_name_list: A list of node names. If None, calculate for all nodes.

        Returns:
            The average energy consumption.
        """
        if not node_name_list:
            node_list = self.get_nodes().values()
        else:
            node_list = [self.get_node(node_name) for node_name in node_name_list]

        total_energy = sum(node.energy_consumption for node in node_list)
        return total_energy / len(node_list) if node_list else 0

    def node_energy(self, node_name: str) -> float:
        """
        Return the energy consumption of a specific node.

        Args:
            node_name: The name of the node.

        Returns:
            The energy consumption of the node.
        """
        return self.get_node(node_name).energy_consumption

    def get_node(self, name: str) -> Node:
        """
        Return the node by its name.

        Args:
            name: The name of the node.

        Returns:
            The Node object.
        """
        return self.infrastructure.get_node(name)

    def get_link(self, src_name: str, dst_name: str, key=0) -> Link:
        """
        Return the link between two nodes.

        Args:
            src_name: The name of the source node.
            dst_name: The name of the destination node.
            key: Optional key to identify a specific link between the nodes (for multi-graphs).

        Returns:
            The Link object.
        """
        return self.infrastructure.get_link(src_name, dst_name, key)

    def get_nodes(self):
        """Return all nodes in the infrastructure."""
        return self.infrastructure.get_nodes()

    def get_wired_nodes(self):
        """Return all wired nodes in the infrastructure."""
        return self.infrastructure.get_wired_nodes()

    def get_links(self):
        """Return all links in the infrastructure."""
        return self.infrastructure.get_links()

    def add_unilateral_link(self, src_name: str, dst_name: str, bandwidth: float, base_latency: float = 0):
        """
        Add a unilateral link between two nodes.

        Args:
            src_name: The name of the source node.
            dst_name: The name of the destination node.
            bandwidth: The maximum bandwidth of the link.
            base_latency: The base latency of the link (default is 0).
        """
        self.infrastructure.add_link(
            Link(self.infrastructure.get_node(src_name), self.infrastructure.get_node(dst_name),
                 max_bandwidth=bandwidth, base_latency=base_latency)
        )

    def add_bilateral_links(
        self, src_name: str, dst_name: str, bandwidth: Union[float, List], base_latency: float = 0
    ):
        """
        Add bilateral links between two nodes.

        This creates two links: one from src to dst and one from dst to src.
        Bandwidth can be a single float (for symmetric links) or a list of two floats
        [bandwidth_src_to_dst, bandwidth_dst_to_src].

        Args:
            src_name: The name of the first node.
            dst_name: The name of the second node.
            bandwidth: The maximum bandwidth(s) of the links.
            base_latency: The base latency of the links (default is 0).
        """
        # Add link from source to destination
        self.infrastructure.add_link(
            Link(self.infrastructure.get_node(src_name), self.infrastructure.get_node(dst_name),
                 max_bandwidth=bandwidth[0] if isinstance(bandwidth, List) else bandwidth,
                 base_latency=base_latency)
        )
        # Add link from destination to source
        self.infrastructure.add_link(
            Link(self.infrastructure.get_node(dst_name), self.infrastructure.get_node(src_name),
                 max_bandwidth=bandwidth[1] if isinstance(bandwidth, List) else bandwidth,
                 base_latency=base_latency)
        )

    def reset(self):
        """Reset all nodes and links in the infrastructure."""
        for node in self.get_nodes().values():
            node.reset()
            if node.flag_only_wireless and not getattr(node, "default_dst_locked", False):
                node.update_access_dst_nodes(self.get_nodes())
                node.lock_default_dst_node()

        for link in self.get_links().values():
            link.reset()

    def get_wireless_channel_cfg(self) -> dict:
        return self.wireless_channel_cfg.copy()

    def get_node_defaults(self) -> dict:
        """Return a shallow copy of the node defaults."""
        return self.node_defaults.copy()

    def get_wireless_node_defaults(self) -> dict:
        """Return a shallow copy of the wireless-node-specific defaults."""
        return self.wireless_node_defaults.copy()

    def send_data_flow(self, data_flow: DataFlow, links=None, src_name: str = None, 
                       dst_name: str = None, weight=None):
        """
        Simulate a data flow in the infrastructure from source to destination.

        Args:
            data_flow: The DataFlow object to simulate.
            links: Optional list of links for the data flow to traverse. If None,
                   the shortest path between src_name and dst_name is used.
            src_name: The name of the source node (required if links is None).
            dst_name: The name of the destination node (required if links is None).
            weight: Optional weight function for shortest path calculation.
        """
        # If no specific links are provided, find the shortest path
        if not links:
            links = self.infrastructure.get_shortest_links(src_name, dst_name, weight)
        # Allocate the data flow to the specified or found links
        data_flow.allocate(links)

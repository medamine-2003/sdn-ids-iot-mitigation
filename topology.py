#!/usr/bin/env python3
r"""Mininet OpenFlow 1.3 testbed for the SDN Intrusion Detection & Auto-Mitigation project.

Loop-free 3-switch hierarchical topology on 10.0.0.0/24 (tree rooted at s1):

                       [c0: 127.0.0.1:6653]
                                |
                   +------------+------------+
                   |            |            |
                 [s2] -------- [s1] -------- [s3]
              User/Access      Core        IoT Zone
              /    |    \       |          /      \
            h1    h2   att1    srv1      iot1    iot2

Switches (all OpenFlow13):
    s1 (Core)                 : srv1 (10.0.0.5)
    s2 (User/External Access) : linked to s1; h1 (10.0.0.1), h2 (10.0.0.2), att1 (10.0.0.6)
    s3 (IoT Zone)             : linked to s1; iot1 (10.0.0.3), iot2 (10.0.0.4)

Connects to a remote Ryu OpenFlow 1.3 controller at 127.0.0.1:6653.
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

from mininet.cli import CLI
from mininet.log import info, setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController


SWITCH_SPECS: List[Tuple[str, str]] = [
    ("s1", "Core switch"),
    ("s2", "User/External Access edge switch"),
    ("s3", "IoT Zone edge switch"),
]

# Loop-free hierarchical uplinks (tree rooted at s1; no s2 <-> s3 link)
INTER_SWITCH_LINKS: List[Tuple[str, str]] = [
    ("s2", "s1"),
    ("s3", "s1"),
]

# (host_name, ip_cidr, mac, switch_name, role)
HOST_SPECS: List[Tuple[str, str, str, str, str]] = [
    ("srv1", "10.0.0.5/24", "00:00:00:00:00:05", "s1", "Target server"),
    ("h1", "10.0.0.1/24", "00:00:00:00:00:01", "s2", "Legitimate user host 1"),
    ("h2", "10.0.0.2/24", "00:00:00:00:00:02", "s2", "Legitimate user host 2"),
    ("att1", "10.0.0.6/24", "00:00:00:00:00:06", "s2", "Attacker host"),
    ("iot1", "10.0.0.3/24", "00:00:00:00:00:03", "s3", "Simulated IoT device 1"),
    ("iot2", "10.0.0.4/24", "00:00:00:00:00:04", "s3", "Simulated IoT device 2"),
]


def verify_loop_free() -> None:
    """Verify the defined switch + host link graph is connected and strictly acyclic."""
    nodes = {sw for sw, _ in SWITCH_SPECS} | {h for h, *_ in HOST_SPECS}
    edges: List[Tuple[str, str]] = list(INTER_SWITCH_LINKS) + [
        (h, sw) for h, _, _, sw, _ in HOST_SPECS
    ]

    parent: Dict[str, str] = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            raise ValueError(f"Topology loop detected involving link ({u}, {v})")
        parent[ru] = rv

    if len(edges) != len(nodes) - 1:
        raise ValueError(
            f"Topology is not a single tree: {len(nodes)} nodes, {len(edges)} edges"
        )


def build_network(controller_ip: str = "127.0.0.1", controller_port: int = 6653) -> Mininet:
    """Create and configure the loop-free 3-switch OpenFlow 1.3 Mininet network."""
    verify_loop_free()

    net = Mininet(
        controller=None,
        switch=OVSSwitch,
        build=False,
        autoSetMacs=False,
    )

    info(f"*** Adding RemoteController c0 ({controller_ip}:{controller_port})\n")
    net.addController(
        "c0",
        controller=RemoteController,
        ip=controller_ip,
        port=controller_port,
    )

    info("*** Adding OpenFlow 1.3 switches (s1, s2, s3)\n")
    switches: Dict[str, object] = {}
    for sw_name, role in SWITCH_SPECS:
        switches[sw_name] = net.addSwitch(sw_name, cls=OVSSwitch, protocols="OpenFlow13")
        info(f"    {sw_name:<5} OpenFlow13  ({role})\n")

    info("*** Adding loop-free inter-switch uplinks\n")
    for edge_sw, core_sw in INTER_SWITCH_LINKS:
        net.addLink(switches[edge_sw], switches[core_sw])
        info(f"    {edge_sw} <---> {core_sw}\n")

    info("*** Adding hosts and access links\n")
    hosts: Dict[str, object] = {}
    for name, ip, mac, sw_name, role in HOST_SPECS:
        host = net.addHost(name, ip=ip, mac=mac)
        net.addLink(host, switches[sw_name])
        hosts[name] = host
        info(f"    {name:<5} {ip:<13} {mac} -> {sw_name}  ({role})\n")

    net.build()
    return net


def run_topology(controller_ip: str = "127.0.0.1", controller_port: int = 6653) -> None:
    """Start the Mininet topology, launch the interactive CLI, and clean up on exit."""
    setLogLevel("info")
    net = build_network(controller_ip=controller_ip, controller_port=controller_port)

    try:
        info("*** Starting network\n")
        net.start()

        info("\n*** SDN IDS 3-Switch Hierarchical Testbed Ready\n")
        info(
            "*** Switches s1 (Core), s2 (User/Access), s3 (IoT Zone) using OpenFlow13 -> controller c0 (%s:%d)\n",
            controller_ip,
            controller_port,
        )
        info("*** Example CLI checks:\n")
        info("    mininet> pingall\n")
        info("    mininet> srv1 ./venv/bin/python traffic_sim.py server &\n")
        info("    mininet> h1 ./venv/bin/python traffic_sim.py normal --mode all --target 10.0.0.5 &\n")
        info("    mininet> att1 ./venv/bin/python traffic_sim.py attack --type syn-flood --target 10.0.0.5\n\n")

        CLI(net)
    finally:
        info("*** Stopping network\n")
        net.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the Mininet OpenFlow 1.3 testbed for SDN IDS & Auto-Mitigation."
    )
    parser.add_argument(
        "--controller-ip",
        default="127.0.0.1",
        help="Remote Ryu controller IP address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--controller-port",
        type=int,
        default=6653,
        help="Remote Ryu controller OpenFlow port (default: 6653)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_topology(controller_ip=args.controller_ip, controller_port=args.controller_port)

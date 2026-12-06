#!/usr/bin/env python3
"""Traffic simulator for the SDN Intrusion Detection & Auto-Mitigation testbed.

Provides both reusable helper functions and a CLI to run:
  1. `server`: Lightweight HTTP (8000) + MQTT-like TCP/UDP (1883) listener on `srv1`.
  2. `normal`: Continuous benign HTTP, MQTT-like UDP/TCP telemetry, and ICMP ping
               flows from `h1`, `h2`, `iot1`, `iot2` to `srv1`.
  3. `attack`: Safely throttled attack scenarios from `att1` to `srv1`
               (`icmp-flood`, `syn-flood`, `udp-flood`, `port-scan`, `brute-force`)
               using standard Linux tools (`ping`, `hping3`, `nmap`) with pure-Python
               socket fallbacks so every mode works out of the box on a 6 GB RAM VM.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import random
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.request
from typing import List, Optional


DEFAULT_TARGET_IP = "10.0.0.5"
DEFAULT_HTTP_PORT = 8000
DEFAULT_MQTT_PORT = 1883

# Safe defaults for a 6 GB RAM VM
MAX_SAFE_PPS = 800


_STOP_EVENT = threading.Event()


def _install_signal_handlers() -> None:
    def _handle(signum: int, _frame: object) -> None:
        _STOP_EVENT.set()

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)


# ----------------------------------------------------------------------
# 1. Target Server Helpers (run on srv1 / 10.0.0.5)
# ----------------------------------------------------------------------


class _QuietHTTPHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        body = json.dumps({"status": "ok", "service": "sdn-srv1", "ts": time.time()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return  # Keep terminal output clean


class _ReusableTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _run_udp_sink(bind_ip: str, port: int) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((bind_ip, port))
    sock.settimeout(1.0)
    try:
        while not _STOP_EVENT.is_set():
            try:
                data, addr = sock.recvfrom(2048)
                if data:
                    sock.sendto(b"ACK", addr)
            except socket.timeout:
                continue
            except OSError:
                break
    finally:
        sock.close()


def _run_tcp_sink(bind_ip: str, port: int) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind_ip, port))
    srv.listen(64)
    srv.settimeout(1.0)
    try:
        while not _STOP_EVENT.is_set():
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(0.5)
                try:
                    _ = conn.recv(1024)
                    conn.sendall(b"MQTT-ACK\n")
                except OSError:
                    pass
    finally:
        srv.close()


def run_target_server(
    bind_ip: str = "0.0.0.0",
    http_port: int = DEFAULT_HTTP_PORT,
    mqtt_port: int = DEFAULT_MQTT_PORT,
) -> None:
    """Start lightweight HTTP + MQTT-like TCP/UDP listeners on srv1."""
    print(f"[SERVER] Starting HTTP on {bind_ip}:{http_port} and MQTT TCP/UDP sink on {bind_ip}:{mqtt_port}")
    http_srv = _ReusableTCPServer((bind_ip, http_port), _QuietHTTPHandler)

    threads = [
        threading.Thread(target=http_srv.serve_forever, daemon=True),
        threading.Thread(target=_run_udp_sink, args=(bind_ip, mqtt_port), daemon=True),
        threading.Thread(target=_run_tcp_sink, args=(bind_ip, mqtt_port), daemon=True),
    ]
    for t in threads:
        t.start()

    try:
        while not _STOP_EVENT.is_set():
            time.sleep(0.5)
    finally:
        http_srv.shutdown()
        http_srv.server_close()
        print("[SERVER] Stopped.")


# ----------------------------------------------------------------------
# 2. Normal Traffic Generators (run on h1, h2, iot1, iot2)
# ----------------------------------------------------------------------


def generate_normal_icmp(target_ip: str, duration: int = 0, interval: float = 1.0) -> None:
    """Send steady normal ICMP ping traffic (~1 pkt/sec)."""
    cmd = ["ping", "-i", str(max(interval, 0.5)), target_ip]
    if duration > 0:
        cmd = ["ping", "-w", str(duration), "-i", str(max(interval, 0.5)), target_ip]
    print(f"[NORMAL:ICMP] Running: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while proc.poll() is None and not _STOP_EVENT.is_set():
            time.sleep(0.5)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=3)


def generate_normal_http(
    target_ip: str,
    port: int = DEFAULT_HTTP_PORT,
    duration: int = 0,
    interval: float = 1.2,
) -> None:
    """Periodically issue normal HTTP GET requests to srv1."""
    url = f"http://{target_ip}:{port}/status"
    print(f"[NORMAL:HTTP] Polling {url} every ~{interval:.1f}s")
    deadline = time.time() + duration if duration > 0 else float("inf")
    while not _STOP_EVENT.is_set() and time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                resp.read()
        except Exception:
            pass
        time.sleep(max(0.3, interval + random.uniform(-0.2, 0.3)))


def generate_normal_mqtt(
    target_ip: str,
    port: int = DEFAULT_MQTT_PORT,
    proto: str = "udp",
    duration: int = 0,
    interval: float = 1.5,
) -> None:
    """Emit periodic small MQTT-like IoT sensor telemetry packets (UDP or TCP)."""
    print(f"[NORMAL:MQTT-{proto.upper()}] Sending telemetry to {target_ip}:{port} every ~{interval:.1f}s")
    deadline = time.time() + duration if duration > 0 else float("inf")
    seq = 0
    while not _STOP_EVENT.is_set() and time.time() < deadline:
        seq += 1
        payload = json.dumps(
            {
                "topic": "iot/sensors/env",
                "seq": seq,
                "temp_c": round(21.5 + random.uniform(-1.5, 1.5), 2),
                "humidity": round(48.0 + random.uniform(-5.0, 5.0), 1),
            }
        ).encode()

        if proto.lower() == "udp":
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(1.0)
            try:
                sock.sendto(payload, (target_ip, port))
            except OSError:
                pass
            finally:
                sock.close()
        else:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1.5)
            try:
                sock.connect((target_ip, port))
                sock.sendall(payload)
                _ = sock.recv(128)
            except OSError:
                pass
            finally:
                sock.close()

        time.sleep(max(0.4, interval + random.uniform(-0.2, 0.4)))


def run_normal_traffic(
    mode: str,
    target_ip: str,
    http_port: int = DEFAULT_HTTP_PORT,
    mqtt_port: int = DEFAULT_MQTT_PORT,
    duration: int = 0,
) -> None:
    """Run one or all benign traffic generators concurrently."""
    threads: List[threading.Thread] = []
    if mode in {"icmp", "all"}:
        threads.append(threading.Thread(target=generate_normal_icmp, args=(target_ip, duration), daemon=True))
    if mode in {"http", "all"}:
        threads.append(
            threading.Thread(target=generate_normal_http, args=(target_ip, http_port, duration), daemon=True)
        )
    if mode in {"mqtt-udp", "mqtt", "all"}:
        threads.append(
            threading.Thread(
                target=generate_normal_mqtt,
                args=(target_ip, mqtt_port, "udp", duration),
                daemon=True,
            )
        )
    if mode in {"mqtt-tcp", "all"}:
        threads.append(
            threading.Thread(
                target=generate_normal_mqtt,
                args=(target_ip, mqtt_port, "tcp", duration),
                daemon=True,
            )
        )

    for t in threads:
        t.start()

    try:
        while any(t.is_alive() for t in threads) and not _STOP_EVENT.is_set():
            time.sleep(0.5)
    finally:
        _STOP_EVENT.set()
        for t in threads:
            t.join(timeout=2.0)


# ----------------------------------------------------------------------
# 3. Throttled Attack Scenarios (run on att1 / 10.0.0.6)
# ----------------------------------------------------------------------


def _run_external_command(cmd: List[str], duration: int) -> None:
    """Run a system tool (`hping3`, `nmap`, `ping`) safely with a hard time cap."""
    print(f"[ATTACK] Executing: {' '.join(cmd)} (timeout={duration}s)")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + duration
    try:
        while proc.poll() is None and not _STOP_EVENT.is_set() and time.time() < deadline:
            time.sleep(0.25)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


def attack_icmp_flood(target_ip: str, duration: int = 15, pps: int = 400) -> None:
    """Throttled ICMP flood using hping3 (or fast ping fallback)."""
    pps = min(max(pps, 100), MAX_SAFE_PPS)
    interval_us = max(int(1_000_000 / pps), 1250)
    count = pps * duration

    if shutil.which("hping3"):
        cmd = ["hping3", "--icmp", "-i", f"u{interval_us}", "-c", str(count), target_ip]
        _run_external_command(cmd, duration)
    else:
        interval_sec = max(1.0 / pps, 0.002)
        cmd = ["ping", "-i", f"{interval_sec:.4f}", "-c", str(count), "-q", target_ip]
        _run_external_command(cmd, duration)


def attack_syn_flood(target_ip: str, port: int = DEFAULT_HTTP_PORT, duration: int = 15, pps: int = 400) -> None:
    """Throttled TCP SYN flood using hping3 (or Python TCP burst fallback)."""
    pps = min(max(pps, 100), MAX_SAFE_PPS)
    interval_us = max(int(1_000_000 / pps), 1250)
    count = pps * duration

    if shutil.which("hping3"):
        cmd = ["hping3", "-S", "-p", str(port), "-i", f"u{interval_us}", "-c", str(count), target_ip]
        _run_external_command(cmd, duration)
        return

    print(f"[ATTACK:SYN-FALLBACK] hping3 not found; running throttled TCP burst -> {target_ip}:{port} (~{pps} pps)")
    delay = 1.0 / pps
    deadline = time.time() + duration
    sent = 0
    while not _STOP_EVENT.is_set() and time.time() < deadline:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setblocking(False)
        try:
            sock.connect_ex((target_ip, port))
            sent += 1
        except OSError:
            pass
        finally:
            sock.close()
        time.sleep(delay)
    print(f"[ATTACK:SYN-FALLBACK] Completed ({sent} connection attempts).")


def attack_udp_flood(
    target_ip: str,
    port: int = DEFAULT_MQTT_PORT,
    duration: int = 15,
    pps: int = 400,
    payload_bytes: int = 180,
) -> None:
    """Throttled UDP flood using hping3 or pure-Python rate-limited UDP generator."""
    pps = min(max(pps, 100), MAX_SAFE_PPS)
    payload_bytes = min(max(payload_bytes, 32), 1024)

    if shutil.which("hping3"):
        interval_us = max(int(1_000_000 / pps), 1250)
        count = pps * duration
        cmd = [
            "hping3",
            "--udp",
            "-p",
            str(port),
            "-d",
            str(payload_bytes),
            "-i",
            f"u{interval_us}",
            "-c",
            str(count),
            target_ip,
        ]
        _run_external_command(cmd, duration)
        return

    print(f"[ATTACK:UDP-FLOOD] Sending throttled UDP flood -> {target_ip}:{port} (~{pps} pps, {duration}s)")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    payload = os.urandom(payload_bytes)
    delay = 1.0 / pps
    deadline = time.time() + duration
    sent = 0
    try:
        while not _STOP_EVENT.is_set() and time.time() < deadline:
            t_start = time.perf_counter()
            try:
                sock.sendto(payload, (target_ip, port))
                sent += 1
            except OSError:
                pass
            elapsed = time.perf_counter() - t_start
            if delay > elapsed:
                time.sleep(delay - elapsed)
    finally:
        sock.close()
    print(f"[ATTACK:UDP-FLOOD] Completed ({sent} UDP packets sent).")


def attack_port_scan(target_ip: str, start_port: int = 1, end_port: int = 1024, duration: int = 20) -> None:
    """Throttled port scan using nmap (or pure-Python TCP connect scanner fallback)."""
    if shutil.which("nmap"):
        scan_flag = "-sS" if os.geteuid() == 0 else "-sT"
        cmd = ["nmap", scan_flag, "-T3", "-p", f"{start_port}-{end_port}", "--max-rate", "150", target_ip]
        _run_external_command(cmd, duration)
        return

    print(f"[ATTACK:PORT-SCAN] nmap not found; scanning {target_ip} ports {start_port}-{end_port}")
    deadline = time.time() + duration
    probed = 0
    for port in range(start_port, end_port + 1):
        if _STOP_EVENT.is_set() or time.time() >= deadline:
            break
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.05)
        try:
            sock.connect_ex((target_ip, port))
            probed += 1
        except OSError:
            pass
        finally:
            sock.close()
        time.sleep(0.01)
    print(f"[ATTACK:PORT-SCAN] Completed ({probed} ports probed).")


def attack_brute_force(target_ip: str, port: int = 22, duration: int = 15, pps: int = 60) -> None:
    """Simulated TCP brute-force authentication attempts on a login/service port."""
    pps = min(max(pps, 25), 120)
    print(f"[ATTACK:BRUTE-FORCE] Running simulated auth attempts -> {target_ip}:{port} (~{pps} req/s, {duration}s)")
    delay = 1.0 / pps
    deadline = time.time() + duration
    attempts = 0
    payload = b"USER admin\r\nPASS incorrect_password_attempt_0001\r\n"
    while not _STOP_EVENT.is_set() and time.time() < deadline:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.25)
        try:
            sock.connect((target_ip, port))
            sock.sendall(payload)
            attempts += 1
        except OSError:
            attempts += 1
        finally:
            sock.close()
        time.sleep(delay)
    print(f"[ATTACK:BRUTE-FORCE] Completed ({attempts} attempts).")


# ----------------------------------------------------------------------
# CLI Entrypoint
# ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Traffic generator for the SDN Intrusion Detection & Auto-Mitigation demo."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # server
    p_srv = sub.add_parser("server", help="Start lightweight HTTP & MQTT-like listeners on srv1.")
    p_srv.add_argument("--bind", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    p_srv.add_argument("--http-port", type=int, default=DEFAULT_HTTP_PORT, help="HTTP port (default: 8000)")
    p_srv.add_argument("--mqtt-port", type=int, default=DEFAULT_MQTT_PORT, help="MQTT TCP/UDP port (default: 1883)")

    # normal
    p_norm = sub.add_parser("normal", help="Generate continuous benign traffic toward srv1.")
    p_norm.add_argument(
        "--mode",
        choices=["icmp", "http", "mqtt", "mqtt-udp", "mqtt-tcp", "all"],
        default="all",
        help="Normal traffic type (default: all)",
    )
    p_norm.add_argument("--target", default=DEFAULT_TARGET_IP, help=f"Target IP (default: {DEFAULT_TARGET_IP})")
    p_norm.add_argument("--http-port", type=int, default=DEFAULT_HTTP_PORT)
    p_norm.add_argument("--mqtt-port", type=int, default=DEFAULT_MQTT_PORT)
    p_norm.add_argument("--duration", type=int, default=0, help="Duration in seconds (0 = run until stopped)")

    # attack
    p_att = sub.add_parser("attack", help="Launch a safely throttled attack from att1 toward srv1.")
    p_att.add_argument(
        "--type",
        dest="attack_type",
        choices=["icmp-flood", "syn-flood", "udp-flood", "port-scan", "brute-force"],
        required=True,
        help="Attack scenario to run",
    )
    p_att.add_argument("--target", default=DEFAULT_TARGET_IP, help=f"Target IP (default: {DEFAULT_TARGET_IP})")
    p_att.add_argument("--port", type=int, default=None, help="Target port (defaults vary by attack type)")
    p_att.add_argument("--duration", type=int, default=15, help="Attack duration in seconds (default: 15)")
    p_att.add_argument(
        "--rate",
        type=int,
        default=400,
        help=f"Packets/requests per second, safely capped at {MAX_SAFE_PPS} (default: 400)",
    )

    return parser


def main() -> int:
    _install_signal_handlers()
    args = build_parser().parse_args()

    if args.command == "server":
        run_target_server(bind_ip=args.bind, http_port=args.http_port, mqtt_port=args.mqtt_port)
    elif args.command == "normal":
        run_normal_traffic(
            mode=args.mode,
            target_ip=args.target,
            http_port=args.http_port,
            mqtt_port=args.mqtt_port,
            duration=args.duration,
        )
    elif args.command == "attack":
        if args.attack_type == "icmp-flood":
            attack_icmp_flood(target_ip=args.target, duration=args.duration, pps=args.rate)
        elif args.attack_type == "syn-flood":
            attack_syn_flood(
                target_ip=args.target,
                port=args.port or DEFAULT_HTTP_PORT,
                duration=args.duration,
                pps=args.rate,
            )
        elif args.attack_type == "udp-flood":
            attack_udp_flood(
                target_ip=args.target,
                port=args.port or DEFAULT_MQTT_PORT,
                duration=args.duration,
                pps=args.rate,
            )
        elif args.attack_type == "port-scan":
            attack_port_scan(target_ip=args.target, duration=args.duration)
        elif args.attack_type == "brute-force":
            attack_brute_force(
                target_ip=args.target,
                port=args.port or 22,
                duration=args.duration,
                pps=min(args.rate, 100),
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())

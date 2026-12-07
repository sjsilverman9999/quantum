#!/usr/bin/env python3
"""
Black-Scholes Field & Soliton Analyzer (Alpaca WebSocket Ingestion)
Author: Steve Silverman
"""

import asyncio
import json
import os
import sys
import time
from datetime import datetime
import numpy as np
import pandas as pd
import scipy.signal as signal
import matplotlib.pyplot as plt
import websockets

# Alpaca API Credentials (Fallback to environment variables)
ALPACA_KEY_ID = os.getenv("ALPACA_KEY_ID", "PKGGSEQA2PBCNF3ETU4C4JQ6Y6")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "Bh7mSFgjA4ujFNyaWkGVzdsRMv452BdpdCY8Gm4e6QMv")


class LiveBlackScholesFieldAnalyzer:
    def __init__(self, symbol="NVDA", feed="iex", capture_duration_sec=30, sampling_rate_hz=10,
                 key_id=None, secret_key=None, output_dir=None):
        self.symbol = symbol.upper()
        self.feed = feed.lower()
        self.duration = capture_duration_sec
        self.sampling_rate = sampling_rate_hz
        self.key_id = key_id or ALPACA_KEY_ID
        self.secret_key = secret_key or ALPACA_SECRET_KEY

        # Set output path
        self.output_dir = output_dir or os.getcwd()
        os.makedirs(self.output_dir, exist_ok=True)

        self.data_stream = []
        self.timestamps = []
        self.is_streaming = False

    async def stream_websocket_data(self):
        """
        Connects to Alpaca WebSocket with extended handshake timeouts,
        automatic retry loops, and graceful connection recovery.
        """
        ws_url = f"wss://stream.data.alpaca.markets/v2/{self.feed}"
        print(f"[+] Connecting to Alpaca WebSocket ({self.feed.upper()}) for {self.symbol}...")

        self.is_streaming = True
        start_time = time.time()
        max_retries = 3
        retry_count = 0

        while (time.time() - start_time) < self.duration and retry_count < max_retries:
            try:
                # open_timeout=20 prevents premature handshake timeouts during network jitter
                async with websockets.connect(
                        ws_url,
                        open_timeout=20,
                        ping_interval=20,
                        ping_timeout=20
                ) as ws:
                    greeting = await ws.recv()

                    # Authenticate
                    auth_msg = json.dumps({
                        "action": "auth",
                        "key": self.key_id,
                        "secret": self.secret_key
                    })
                    await ws.send(auth_msg)
                    auth_resp = await ws.recv()

                    if "auth failed" in auth_resp.lower():
                        print("[!] Alpaca Auth Failed. Check API credentials.")
                        break

                    # Subscribe to Trade Ticks
                    sub_msg = json.dumps({"action": "subscribe", "trades": [self.symbol]})
                    await ws.send(sub_msg)
                    await ws.recv()

                    print(f"[+] Live streaming active. Capturing tick data for {self.symbol}...")
                    retry_count = 0  # Reset counter on successful connection

                    while (time.time() - start_time) < self.duration:
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
                            events = json.loads(msg)

                            for event in events:
                                if event.get("T") == "t" and event.get("S") == self.symbol:
                                    price = float(event["p"])
                                    raw_ts = event["t"].replace("Z", "+00:00")
                                    ts = datetime.fromisoformat(raw_ts)

                                    self.data_stream.append(price)
                                    self.timestamps.append(ts)
                        except asyncio.TimeoutError:
                            continue

            except (asyncio.TimeoutError, websockets.exceptions.WebSocketException, OSError) as e:
                retry_count += 1
                time_left = self.duration - (time.time() - start_time)
                if time_left > 5 and retry_count < max_retries:
                    print(
                        f"[!] Network connection issue ({type(e).__name__}: {e}). Retry {retry_count}/{max_retries} in 2s...")
                    await asyncio.sleep(2)
                else:
                    print(f"[!] WebSocket stream unviable: {e}")
                    break

        self.is_streaming = False

    def generate_synthetic_bs_field(self, initial_price=125.0, mu=0.05, sigma=0.25):
        """
        Generates a synthetic Black-Scholes price path with superimposed
        soliton wave envelopes when market feeds are offline or low-liquidity.
        """
        print("\n[!] Falling back to Synthetic Field Generator (Black-Scholes simulation)...")
        n_points = int(self.duration * self.sampling_rate)
        dt = 1.0 / self.sampling_rate

        # Geometric Brownian Motion (BS drift-diffusion)
        dW = np.random.normal(0, np.sqrt(dt), n_points)
        drift = (mu - 0.5 * sigma ** 2) * dt
        diffusion = sigma * dW
        returns = drift + diffusion

        # Superimpose soliton envelope (sech profile)
        t = np.linspace(-3, 3, n_points)
        soliton_pulse = 0.005 * (1.0 / np.cosh(2.0 * t)) ** 2
        returns += soliton_pulse

        prices = initial_price * np.exp(np.cumsum(returns))
        now = datetime.now()
        timestamps = [now.timestamp() + i * dt for i in range(n_points)]

        self.data_stream = prices.tolist()
        self.timestamps = [datetime.fromtimestamp(ts) for ts in timestamps]

    def analyze_resonances_and_solitons(self):
        """
        Calculates logarithmic returns, applies FFT spectral density pole detection,
        and derives soliton perturbation envelopes.
        """
        if len(self.data_stream) < 10:
            print("[!] Insufficient tick density for spectral decomposition.")
            return None

        prices = np.array(self.data_stream)
        log_returns = np.diff(np.log(prices))

        # Sampling frequency setup
        fs = self.sampling_rate
        freqs, psd = signal.welch(log_returns, fs=fs, nperseg=min(len(log_returns), 64))

        # Find spectral density resonance peaks
        peaks, _ = signal.find_peaks(psd, height=np.mean(psd))
        resonance_freqs = np.round(freqs[peaks], 2)

        # Soliton Envelope (Hilbert transform)
        analytic_signal = signal.hilbert(log_returns)
        soliton_envelope = np.abs(analytic_signal)

        print(f"Detected Market Resonances: {resonance_freqs.tolist()} Hz")
        return {
            "prices": prices,
            "log_returns": log_returns,
            "freqs": freqs,
            "psd": psd,
            "peaks": peaks,
            "resonance_freqs": resonance_freqs,
            "soliton_envelope": soliton_envelope
        }

    def export_and_plot(self, analysis):
        """Saves diagnostics to CSV and generates field analysis plot."""
        csv_path = os.path.join(self.output_dir, f"field_data_{self.symbol}.csv")
        plot_path = os.path.join(self.output_dir, f"{self.symbol.lower()}_bs_field_solitons.png")

        # Export CSV
        df = pd.DataFrame({
            "timestamp": self.timestamps[:len(self.data_stream)],
            "price": self.data_stream
        })
        df.to_csv(csv_path, index=False)
        print(f"[+] Saved field data to: {csv_path}")

        # Plotting Diagnostic Dashboard
        if analysis is not None:
            fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=False)
            fig.suptitle(f"Black-Scholes Field & Soliton Analysis - {self.symbol}", fontsize=14, fontweight='bold')

            # Subplot 1: Price Trajectory
            axs[0].plot(self.timestamps, self.data_stream, color='#1f77b4', lw=1.5, label='Price Stream')
            axs[0].set_ylabel('Price ($)')
            axs[0].grid(True, alpha=0.3)
            axs[0].legend(loc='upper left')

            # Subplot 2: Log Returns & Soliton Envelope
            axs[1].plot(self.timestamps[1:], analysis["log_returns"], color='#7f7f7f', alpha=0.6, label='Log Returns')
            axs[1].plot(self.timestamps[1:], analysis["soliton_envelope"], color='#d62728', lw=1.8,
                        label='Soliton Envelope')
            axs[1].set_ylabel('Perturbation Amplitude')
            axs[1].grid(True, alpha=0.3)
            axs[1].legend(loc='upper left')

            # Subplot 3: Power Spectral Density (Resonant Poles)
            axs[2].semilogy(analysis["freqs"], analysis["psd"], color='#2ca02c', lw=1.5)
            axs[2].plot(analysis["freqs"][analysis["peaks"]], analysis["psd"][analysis["peaks"]], "x", color='red',
                        markersize=8, label='Resonance Poles')
            axs[2].set_xlabel('Frequency (Hz)')
            axs[2].set_ylabel('PSD')
            axs[2].grid(True, alpha=0.3)
            axs[2].legend(loc='upper right')

            plt.tight_layout()
            plt.savefig(plot_path, dpi=300)
            plt.close()
            print(f"[+] Saved diagnostic plot to: {plot_path}")

    def run(self):
        """Executes ingestion, fallback, spectral analysis, and artifact generation."""
        try:
            asyncio.run(self.stream_websocket_data())
        except Exception as e:
            print(f"[!] WebSocket execution halted: {e}")

        # Trigger synthetic simulation if stream captured insufficient tick density
        if len(self.data_stream) < 10:
            print("[!] Waiting for incoming ticks...")
            print(
                f"[!] No live ticks captured for {self.symbol} (market may be closed or low liquidity on {self.feed.upper()}).")
            self.generate_synthetic_bs_field()

        analysis = self.analyze_resonances_and_solitons()
        self.export_and_plot(analysis)


if __name__ == "__main__":
    # Default target symbol (supports NVDA, AAPL, BTC/USD)
    target_symbol = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    feed_type = "crypto" if "/" in target_symbol else "iex"

    analyzer = LiveBlackScholesFieldAnalyzer(
        symbol=target_symbol,
        feed=feed_type,
        capture_duration_sec=30,
        sampling_rate_hz=10,
        key_id=ALPACA_KEY_ID,
        secret_key=ALPACA_SECRET_KEY,
        output_dir="/home/steve/PycharmProjects/PythonProject24"
    )
    analyzer.run()
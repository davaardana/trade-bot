# Unified Bot Trading Framework (`unified_bot`)

Folder ini berisi 8 repositori referensi yang telah di-clone, 2 paket MetaTrader 5 (`PythonMetaTrader5==3.0.2` dan `open-mt5-gateway`), serta framework terpadu **`unified_bot`** yang menggabungkan pola arsitektur terbaik dari seluruhnya.

## Peta Integrasi Sumber -> `unified_bot`

| Sumber | Kontribusi Utama di `unified_bot` | Modul |
| :--- | :--- | :--- |
| **ta-lib-python** | Registry metadata indikator (`IndicatorSpec`), dual batch + O(1) streaming (`SMAStream`, `EMAStream`, `RSIStream`, `ATRStream`, `MACDStream`) dengan `open_and_fill`, `update`, `peek`, `copy`. | `unified_bot/indicators/` |
| **qlib** | `DataHandler` dengan pemisahan `DK_R` / `DK_I` / `DK_L`, `Processor` pipeline (`ZScoreNorm`, `CSZScoreNorm`, `Fillna`), serta `AlphaFeatureGenerator` bergaya Alpha158 (`KMID`, `KLEN`, `RSV`, `ROC`, dll.). | `unified_bot/data/` |
| **vectorbt** | `VectorizedBacktester.from_signals` untuk sweep multi-kolom parameter secara cepat dengan SL/TP/trailing stop & `compute_metrics()`. | `unified_bot/research/` |
| **backtesting.py** | API `Strategy` hybrid (`init()` + `self.I()` + `next()`), `SignalStrategy`, `TrailingStrategy`, `Trade` dengan bracket SL/TP, `resample_ohlcv(..., label="right")`, dan metrik `_stats`. | `unified_bot/engine/`, `unified_bot/research/` |
| **backtrader** | Siklus warmup otomatis, `Sizer` (`FixedSizer`, `PercentEquitySizer`, `RiskPerTradeSizer`), dan pemodelan `Order`/`Trade`/`SimulatedBroker`. | `unified_bot/engine/`, `unified_bot/risk/` |
| **QuantConnect Lean** | Pipeline 5-tahap `FrameworkRunner`: `UniverseSelectionModel` -> `AlphaModel` (`Insight`) -> `PortfolioConstructionModel` (`PortfolioTarget`) -> `RiskManagementModel` -> `ExecutionModel` (urutan berdasarkan margin impact). | `unified_bot/framework/` |
| **nautilus_trader** | `Clock` (`VirtualClock` vs `LiveClock`), `MessageBus` (pub/sub + antrean perintah `send()`/`drain_commands()` anti-reentrancy), `Cache`, `RiskEngine` (`TradingState` `ACTIVE`/`REDUCING`/`HALTED` + `Throttler`), serta port `DataClient`/`ExecutionClient`. | `unified_bot/core/`, `unified_bot/risk/`, `unified_bot/adapters/` |
| **FinRL** | `TradingEnv` berbasis NumPy pra-alokasi (sell-before-buy, biaya transaksi, turbulence circuit breaker `calculate_turbulence`), serta `RLPolicyStrategy` untuk menjalankan policy RL di `BacktestEngine`. | `unified_bot/rl/`, `unified_bot/data/` |
| **PythonMetaTrader5==3.0.2** | Pola `Result[T, E]` (`Ok`/`Err`) di seluruh batas adapter/risiko, objek nilai `Stop`, dan `MT5DirectAdapter`. | `unified_bot/core/result.py`, `unified_bot/adapters/mt5.py` |
| **open-mt5-gateway** | `MT5GatewayAdapter` lintas-platform (macOS/Linux/Windows) melalui server NDJSON reverse-TCP ke EA `OpenMT5Gateway.mq5`. | `unified_bot/adapters/mt5.py` |

## Menjalankan Demo & Pengujian

```bash
# Jalankan seluruh unit test
.venv/bin/pytest -v tests/test_unified_bot.py

# Jalankan demo end-to-end
.venv/bin/python examples/run_unified_demo.py
```

## Panduan Perintah Lengkap (CLI & Live MetaTrader 5)

Aktifkan virtual environment terlebih dahulu sebelum menjalankan perintah apa pun:

```bash
cd /Users/apple/Desktop/bot-trading
source .venv/bin/activate
export PYTHONPATH=/Users/apple/Desktop/bot-trading
```

### 1. Cek Koneksi MetaTrader 5 (macOS / Wine)
Pastikan aplikasi **`MetaTrader 5`** terbuka, tombol **Algo Trading** menyala **hijau**, dan EA `OpenMT5Gateway` terpasang di chart:

```bash
open-mt5-preflight --host 127.0.0.1 --port 18812 --symbols EURUSD
```

### 2. Latih Model ML & Backtest
```bash
# Latih model Dual-Side Ensemble pada data gabungan Finex + historis 2 tahun
python scripts/run_mt5_bot.py \
  --mode train \
  --symbol EURUSD \
  --csv data/EURUSD_FINEX_MERGED_H1.csv \
  --model-path models/eurusd_finex_h1_dual.pkl

# Backtest + Monte Carlo + ringkasan BUY vs SELL
python scripts/run_mt5_bot.py \
  --mode backtest \
  --symbol EURUSD \
  --csv data/EURUSD_FINEX_MERGED_H1.csv \
  --model-path models/eurusd_finex_h1_dual.pkl \
  --min-conf 0.38 \
  --risk-pct 0.02

# Evaluasi Walk-Forward Out-of-Sample (jujur, termasuk intermarket GBPUSD & USDJPY)
python scripts/evaluate_oos.py \
  --csv data/EURUSD_FINEX_MERGED_H1.csv \
  --intermarket data/GBPUSD_YF_H1.csv data/USDJPY_YF_H1.csv \
  --tp 2.0 --sl 1.0 --cost-pct 0.00007
```

### 3. Jalankan Live Trading di MT5 (dengan Anti-Sleep & Auto-Stop Profit)
Menggunakan launcher siap pakai [start_finex_real_bot.sh](file:///Users/apple/Desktop/bot-trading/scripts/start_finex_real_bot.sh) (otomatis menjalankan `open-mt5-preflight` + `caffeinate -dims` + `close_all` saat profit target tercapai):

```bash
# Default: H1, target profit $0.50, min-conf 0.38, risk 20% (untuk modal ~$10 agar >= 0.01 lot)
./scripts/start_finex_real_bot.sh

# Kustomisasi parameter: <TF> <PROFIT_TARGET_USD> <MIN_CONF> <RISK_PCT>
./scripts/start_finex_real_bot.sh H1 0.50 0.38 0.20
```

Atau jalankan langsung lewat `run_mt5_bot.py`:

```bash
caffeinate -dims python scripts/run_mt5_bot.py \
  --mode live \
  --adapter gateway \
  --host 127.0.0.1 \
  --port 18812 \
  --symbol EURUSD \
  --tf-seconds 3600 \
  --tf-label H1 \
  --htf-rule 4h \
  --model-path models/eurusd_finex_h1_dual.pkl \
  --min-conf 0.38 \
  --risk-pct 0.20 \
  --max-spread 1.5 \
  --profit-target-usd 0.50
```

### 4. Pantau Log 1 Jam Terakhir & Streaming Live
Log live otomatis tersimpan di `logs/mt5_live.log` (berisi sinyal, `[WARNING]` penolakan, `[ORDER EXECUTED]`, dan `[PROFIT TARGET TERCAPAI]`):

```bash
# Tampilkan log 60 menit terakhir
python scripts/watch_logs.py --minutes 60

# Tampilkan log 60 menit terakhir lalu lanjut pantau secara live
python scripts/watch_logs.py --minutes 60 --follow
```

### 5. Unit Test & Demo
```bash
python -m pytest -v tests/test_unified_bot.py
python examples/run_unified_demo.py
python examples/mt5_ml_research_and_live.py
```

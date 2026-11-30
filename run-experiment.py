"""Standalone live experiment adapted from Berkeley's IndicatorOracle.
Original: https://github.com/Bitcoin-Price-Prediction/btcpredictor
Original LSTM architecture, raw-price training, feature-window selection and
training-loss acceptance rule retained. Modern TA API and completed-candle
close targets replace the legacy data loop. No Firebase or Twitter required.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import csv
import math
import traceback
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import ta
import tensorflow as tf

URL = "https://www.bitstamp.net/api/v2/ohlc/btcusd/"
LOOKBACK, TRAIN_ROWS, EPOCHS, BATCH, RETRIES, REFRESH = 5, 1440, 8, 5, 3, 180
LOG = Path("berkeley-live-results.csv")
FEATURES = ["open", "high", "low", "close", "atr", "bb_low", "bb_mid",
            "bb_high", "cci", "ema", "macd", "mfi", "roc", "rsi", "trix", "willr"]

def say(message):
    print(datetime.now(timezone.utc).strftime("%H:%M:%S UTC"), message, flush=True)

def candles(start, end):
    # Bitstamp gives end precedence when both start and end are supplied.
    count = min(1000, (end-start)//60+2)
    r = requests.get(URL, params={"step": 60, "limit": count,
                                  "end": end+60, "exclude_current_candle": "true"}, timeout=20)
    r.raise_for_status()
    d = pd.DataFrame(r.json()["data"]["ohlc"])
    if d.empty:
        raise RuntimeError("No Bitstamp candles returned")
    d["timestamp"] = d["timestamp"].astype("int64")
    for k in ["open", "high", "low", "close", "volume"]:
        d[k] = d[k].astype(float)
    return d[(d.timestamp >= start) & (d.timestamp <= end)]

def history(boundary):
    start = boundary - TRAIN_ROWS * 60
    d = pd.concat([candles(start, start + 719 * 60),
                   candles(start + 720 * 60, boundary - 60)])
    d = d.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    expected = np.arange(start, boundary, 60)
    missing = np.setdiff1d(expected, d.timestamp.to_numpy())
    if len(missing) and len(missing) <= 5:
        for t in missing:
            d = pd.concat([d, candles(int(t), int(t))], ignore_index=True)
        d = d.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        missing = np.setdiff1d(expected, d.timestamp.to_numpy())
    if len(missing):
        raise RuntimeError(f"Bitstamp returned {len(d)}/{TRAIN_ROWS} candles; {len(missing)} missing; newest missing UTC: {datetime.fromtimestamp(int(missing[-1]),timezone.utc).isoformat()}")
    if not np.array_equal(d.timestamp.to_numpy(), expected):
        raise RuntimeError("Unexpected candle timestamps")
    return d

def feature_matrix(d):
    h, l, c, v = (d[k] for k in ["high", "low", "close", "volume"])
    def best(fn):
        best_score, result = -1.0, None
        for n in range(1, 76):
            try:
                series = fn(n)
                score = abs(series.corr(c.shift(1)))
                if np.isfinite(score) and score > best_score:
                    best_score, result = score, series
            except (ValueError, IndexError, ZeroDivisionError):
                continue
        if result is None:
            return pd.Series(0.0,index=d.index)
        return result
    def bb(n):
        return ta.volatility.BollingerBands(c, window=n, fillna=True)
    f = d[["open", "high", "low", "close"]].copy()
    f["atr"] = best(lambda n: ta.volatility.AverageTrueRange(h,l,c,window=n,fillna=True).average_true_range())
    f["bb_low"] = best(lambda n: bb(n).bollinger_lband())
    f["bb_mid"] = best(lambda n: bb(n).bollinger_mavg())
    f["bb_high"] = best(lambda n: bb(n).bollinger_hband())
    f["cci"] = best(lambda n: ta.trend.cci(h,l,c,window=n,fillna=True))
    f["ema"] = best(lambda n: ta.trend.ema_indicator(c,window=n,fillna=True))
    f["macd"] = ta.trend.MACD(c,window_slow=26,window_fast=12,window_sign=9,fillna=True).macd()
    f["mfi"] = best(lambda n: ta.volume.MFIIndicator(h,l,c,v,window=n,fillna=True).money_flow_index())
    f["roc"] = best(lambda n: ta.momentum.roc(c,window=n,fillna=True))
    f["rsi"] = best(lambda n: ta.momentum.RSIIndicator(c,window=n,fillna=True).rsi())
    f["trix"] = best(lambda n: ta.trend.TRIXIndicator(c,window=n,fillna=True).trix())
    f["willr"] = best(lambda n: ta.momentum.WilliamsRIndicator(h,l,c,lbp=n,fillna=True).williams_r())
    return f[FEATURES].replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(dtype=np.float32)

def train(x, y):
    # Equivalent sequence/target alignment to the original generator.
    seq = np.stack([x[i-LOOKBACK:i] for i in range(LOOKBACK,len(x))])
    targets = y[LOOKBACK:]
    ceiling = float(np.mean(np.diff(y)**2) + 4*np.std(y))
    best_loss, best_weights = math.inf, None
    for i in range(RETRIES):
        model = tf.keras.Sequential([
            tf.keras.layers.LSTM(10,activation="relu",input_shape=(LOOKBACK,x.shape[1])),
            tf.keras.layers.Dense(1)])
        model.compile(optimizer="Nadam",loss="mse")
        say(f"Training attempt {i+1}/{RETRIES} started")
        class Progress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                say(f"  Epoch {epoch+1}/{EPOCHS}: loss={(logs or {}).get('loss',float('nan')):.2f}")
        model.fit(seq,targets,batch_size=BATCH,epochs=EPOCHS,shuffle=False,verbose=0,callbacks=[Progress(),tf.keras.callbacks.TerminateOnNaN()])
        loss = float(model.evaluate(seq,targets,batch_size=BATCH,verbose=0))
        say(f"Training attempt {i+1}/{RETRIES}: loss={loss:.2f}; acceptance ceiling={ceiling:.2f}")
        if np.isfinite(loss) and loss < best_loss:
            best_loss, best_weights = loss, model.get_weights()
    return (best_weights,best_loss) if best_loss < ceiling else (None,best_loss)

def build_inference(weights):
    m = tf.keras.Sequential([
        tf.keras.layers.LSTM(10,activation="relu",input_shape=(LOOKBACK,len(FEATURES))),
        tf.keras.layers.Dense(1)])
    m.set_weights(weights)
    return m

def append_row(row):
    fresh = not LOG.exists() or LOG.stat().st_size == 0
    with LOG.open("a",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if fresh: w.writeheader()
        w.writerow(row)

def main():
    say("Berkeley Indicator adaptation | BTC/USD | one-minute close forecast")
    say("Raw-price LSTM; no orders, no credentials; warm-up excluded from model scores.")
    say("CSV: "+str(LOG.resolve())+" | Ctrl+C to stop.")
    model = None
    pool = ThreadPoolExecutor(max_workers=1)
    future, last_train, last_boundary = None, 0, None
    pending = {}
    errors, bases, directions, wins = [], [], [], []
    try:
        while True:
            boundary = int(time.time()//60)*60
            if boundary == last_boundary or time.time() < boundary+4:
                time.sleep(1)
                continue
            try:
                d = history(boundary)
                if future is not None and future.done():
                    try:
                        weights, loss = future.result()
                        if weights is not None:
                            model = build_inference(weights)
                            say(f"Replacement LSTM accepted (training loss {loss:.2f})")
                        else:
                            say("Candidate rejected; retaining prior model or waiting for first model.")
                    except Exception as exc:
                        say(f"Training failed: {exc}")
                        traceback.print_exc()
                    future = None
                    last_train = time.time()
                # Score only the exact target candle; never use a different minute.
                actuals = dict(zip(d.timestamp+60,d.close))
                for target, (issued,base,pred) in list(pending.items()):
                    if target in actuals:
                        actual = float(actuals[target])
                        e,b = abs(pred-actual),abs(base-actual)
                        errors.append(e); bases.append(b); wins.append(e<b)
                        direction = int(np.sign(pred-base)==np.sign(actual-base))
                        directions.append(direction)
                        append_row(dict(issued_utc=issued,target_utc=datetime.fromtimestamp(target,timezone.utc).isoformat(),
                                        base=base,prediction=pred,actual=actual,model_error=e,baseline_error=b,
                                        direction_correct=direction))
                        say(f"Scored: actual ${actual:,.2f} | model MAE ${np.mean(errors[-60:]):,.2f} | baseline MAE ${np.mean(bases[-60:]):,.2f} | wins {100*np.mean(wins[-60:]):.1f}% | direction {100*np.mean(directions[-60:]):.1f}% | n={len(errors)}")
                        del pending[target]
                    elif target < int(d.timestamp.iloc[0])+60:
                        say(f"Missed target {target}; excluded from metrics.")
                        del pending[target]
                x = feature_matrix(d)
                y = d.close.to_numpy(dtype=np.float32)
                if future is None and time.time()-last_train>=REFRESH:
                    say("Training LSTM on the last 1440 completed minute candles...")
                    future = pool.submit(train,x.copy(),y.copy())
                if model is not None and time.time() < boundary+60:
                    pred = float(model(x[-LOOKBACK:][None,:,:],training=False).numpy()[0,0])
                    if np.isfinite(pred):
                        pending[boundary+60] = (datetime.now(timezone.utc).isoformat(),float(d.close.iloc[-1]),pred)
                        say(f"BTC ${d.close.iloc[-1]:,.2f} | next minute ${pred:,.2f}")
                    else:
                        say("Nonfinite prediction; skipped.")
                elif model is None:
                    say(f"BTC ${y[-1]:,.2f} | waiting for accepted model")
                else:
                    say("Minute elapsed before inference; skipped.")
                last_boundary = boundary
            except Exception as exc:
                say(f"Data/feature error: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                time.sleep(10)
    except KeyboardInterrupt:
        say("Stopping; completed results are saved.")
    finally:
        pool.shutdown(wait=False,cancel_futures=True)

if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        boundary = int(time.time()//60)*60
        if time.time() < boundary+10:
            boundary -= 60
        say("Checking Bitstamp and technical indicators...")
        d = history(boundary)
        x = feature_matrix(d)
        assert x.shape == (TRAIN_ROWS,len(FEATURES)) and np.isfinite(x).all()
        say(f"PASS: {len(d)} candles, {x.shape[1]} finite features, TensorFlow {tf.__version__}")
    else:
        main()

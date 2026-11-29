"""Technical Analysis Agent — 7 strategies, institutional-grade indicators.

Reference: QuantConnect, virattt/ai-hedge-fund, freqtrade
Strategies: Trend, Mean Reversion, Momentum, Volume/Order Flow,
            Volatility/Breakout, Market Structure, Market Cycle

Includes dynamic weight adjustment based on historical accuracy.
"""

import numpy as np
import pandas as pd
from src.utils.weight_adjuster import get_weight_adjuster


def _compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate all indicators in one pass."""
    df = df.copy()

    # --- Trend ---
    df["sma_20"] = df["close"].rolling(20).mean()
    df["sma_50"] = df["close"].rolling(50).mean()
    df["ema_12"] = df["close"].ewm(span=12, adjust=False).mean()
    df["ema_26"] = df["close"].ewm(span=26, adjust=False).mean()
    df["ema_200"] = df["close"].ewm(span=200, adjust=False).mean()

    # MACD
    macd_line = df["ema_12"] - df["ema_26"]
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    df["macd"] = macd_line
    df["macd_signal"] = signal_line
    df["macd_hist"] = macd_line - signal_line

    # ADX (trend strength)
    df = _calc_adx(df, period=14)

    # --- RSI ---
    df["rsi_14"] = _calc_rsi(df["close"], 14)

    # --- Bollinger Bands ---
    df["bb_mid"] = df["close"].rolling(20).mean()
    df["bb_std"] = df["close"].rolling(20).std()
    df["bb_upper"] = df["bb_mid"] + 2 * df["bb_std"]
    df["bb_lower"] = df["bb_mid"] - 2 * df["bb_std"]

    # --- ATR ---
    df["atr"] = _calc_atr(df)

    # --- OBV ---
    df["obv"] = (np.sign(df["close"].diff()) * df["volume"]).fillna(0).cumsum()
    df["obv_sma"] = df["obv"].rolling(20).mean()

    # --- CMF (Chaikin Money Flow) ---
    df["cmf"] = _calc_cmf(df)

    # --- Chandelier Exit ---
    df["chandelier_long"] = df["high"].rolling(22).max() - 3 * df["atr"]
    df["chandelier_short"] = df["low"].rolling(22).min() + 3 * df["atr"]

    # --- KST (Know Sure Thing) ---
    roc1 = df["close"].pct_change(10) * 100
    roc2 = df["close"].pct_change(15) * 100
    roc3 = df["close"].pct_change(20) * 100
    roc4 = df["close"].pct_change(30) * 100
    df["kst"] = roc1.rolling(10).mean() + roc2 * 2 + roc3 * 3 + roc4 * 4
    df["kst_signal"] = df["kst"].rolling(9).mean()

    # --- Stochastic ---
    low_14 = df["low"].rolling(14).min()
    high_14 = df["high"].rolling(14).max()
    df["stoch_k"] = 100 * (df["close"] - low_14) / (high_14 - low_14 + 1e-10)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    # --- VWAP approximation (for daily candles, use cumulative) ---
    typical = (df["high"] + df["low"] + df["close"]) / 3
    df["vwap"] = (typical * df["volume"]).cumsum() / df["volume"].cumsum()

    # --- CCI (Commodity Channel Index) ---
    tp = (df["high"] + df["low"] + df["close"]) / 3
    df["cci_20"] = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).std() + 1e-10)

    # --- Williams %R ---
    highest = df["high"].rolling(14).max()
    lowest = df["low"].rolling(14).min()
    df["williams_r"] = -100 * (highest - df["close"]) / (highest - lowest + 1e-10)

    # --- Fisher Transform ---
    median = (df["high"] + df["low"]) / 2
    maxp = median.rolling(10).max()
    minp = median.rolling(10).min()
    fish_input = (2 * (median - minp) / (maxp - minp + 1e-10) - 1).clip(-0.99, 0.99)
    df["fisher"] = 0.5 * np.log((1 + fish_input) / (1 - fish_input + 1e-10)).rolling(5).mean()
    df["fisher_signal"] = df["fisher"].shift(1)

    # --- VWMA (Volume Weighted Moving Average) ---
    df["vwma_20"] = (df["close"] * df["volume"]).rolling(20).sum() / df["volume"].rolling(20).sum()

    # --- Supertrend ---
    df = _calc_supertrend(df)

    # --- Ichimoku Cloud ---
    df = _calc_ichimoku(df)

    # --- Donchian Channel ---
    df["donchian_high_20"] = df["high"].rolling(20).max()
    df["donchian_low_20"] = df["low"].rolling(20).min()
    df["donchian_mid_20"] = (df["donchian_high_20"] + df["donchian_low_20"]) / 2

    # --- MFI (Money Flow Index) ---
    df["mfi_14"] = _calc_mfi(df, 14)

    return df


def _calc_rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))


def _calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _calc_cmf(df: pd.DataFrame, period: int = 20) -> pd.Series:
    mfm = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / (df["high"] - df["low"] + 1e-10)
    mfv = mfm * df["volume"]
    return mfv.rolling(period).sum() / (df["volume"].rolling(period).sum() + 1e-10)


def _calc_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """Calculate Supertrend indicator."""
    mid = (df["high"] + df["low"]) / 2
    atr = _calc_atr(df, period)
    upper = mid + multiplier * atr
    lower = mid - multiplier * atr

    trend = pd.Series(index=df.index, dtype=float)
    direction = pd.Series(index=df.index, dtype=int)
    prev_upper = upper.iloc[0]
    prev_lower = lower.iloc[0]

    for i in range(len(df)):
        u, l = upper.iloc[i], lower.iloc[i]
        prev_u = upper.iloc[i-1] if i > 0 else u
        prev_l = lower.iloc[i-1] if i > 0 else l
        prev_t = trend.iloc[i-1] if i > 0 else (lower.iloc[0] if i == 0 else -1)
        prev_d = direction.iloc[i-1] if i > 0 else 1

        if u < prev_t + 1e-10 or pd.isna(prev_t):
            final_upper = u
        else:
            final_upper = min(u, prev_t) if not pd.isna(prev_t) else u

        if l > prev_t - 1e-10 or pd.isna(prev_t):
            final_lower = l
        else:
            final_lower = max(l, prev_t) if not pd.isna(prev_t) else l

        if prev_d == 1:
            if df["close"].iloc[i] < final_lower:
                direction.iloc[i] = -1
                trend.iloc[i] = final_upper
            else:
                direction.iloc[i] = 1
                trend.iloc[i] = final_lower
        else:
            if df["close"].iloc[i] > final_upper:
                direction.iloc[i] = 1
                trend.iloc[i] = final_lower
            else:
                direction.iloc[i] = -1
                trend.iloc[i] = final_upper

    df["supertrend"] = trend
    df["supertrend_direction"] = direction
    return df


def _calc_ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Ichimoku Cloud components."""
    high_9 = df["high"].rolling(9).max()
    low_9 = df["low"].rolling(9).min()
    df["ichimoku_tenkan"] = (high_9 + low_9) / 2

    high_26 = df["high"].rolling(26).max()
    low_26 = df["low"].rolling(26).min()
    df["ichimoku_kijun"] = (high_26 + low_26) / 2

    high_52 = df["high"].rolling(52).max()
    low_52 = df["low"].rolling(52).min()
    df["ichimoku_senkou_a"] = ((df["ichimoku_tenkan"] + df["ichimoku_kijun"]) / 2).shift(26)
    df["ichimoku_senkou_b"] = ((high_52 + low_52) / 2).shift(26)

    df["ichimoku_chikou"] = df["close"].shift(-26)
    return df


def _calc_mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Money Flow Index — volume-weighted RSI."""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    mf = tp * df["volume"]
    mf_diff = tp.diff()
    pos_mf = mf.where(mf_diff > 0, 0).rolling(period).sum()
    neg_mf = mf.where(mf_diff < 0, 0).rolling(period).sum()
    mr = pos_mf / (neg_mf + 1e-10)
    return 100 - (100 / (1 + mr))


def _calc_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    high_diff = df["high"].diff()
    low_diff = df["low"].diff()
    plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
    minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
    atr = _calc_atr(df, period)
    plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / (atr + 1e-10)
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / (atr + 1e-10)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    df["adx"] = dx.ewm(span=period, adjust=False).mean()
    df["plus_di"] = plus_di
    df["minus_di"] = minus_di
    return df


# ============================================================
# 7 Strategy Functions
# ============================================================

def _trend_strategy(df: pd.DataFrame) -> dict:
    """Trend Following: SMA/EMA crossover + MACD + ADX filter."""
    l = df.iloc[-1]
    indicators = {}
    score = 0
    weight = 25  # max weight

    # SMA 20/50
    sma20, sma50 = l.get("sma_20"), l.get("sma_50")
    if pd.notna(sma20) and pd.notna(sma50):
        indicators["SMA_20"] = round(float(sma20), 1)
        indicators["SMA_50"] = round(float(sma50), 1)
        if sma20 > sma50:
            score += 1
            indicators["SMA20>50"] = "多头排列"
        else:
            score -= 1
            indicators["SMA20>50"] = "空头排列"

    # MACD
    macd_val = l.get("macd")
    macd_sig = l.get("macd_signal")
    if pd.notna(macd_val) and pd.notna(macd_sig):
        indicators["MACD"] = round(float(macd_val), 1)
        indicators["MACD_Signal"] = round(float(macd_sig), 1)
        if macd_val > macd_sig:
            score += 1
            indicators["MACD"] = "金叉"
        else:
            score -= 1
            indicators["MACD"] = "死叉"

    # EMA 200 filter
    ema200 = l.get("ema_200")
    if pd.notna(ema200):
        indicators["EMA_200"] = round(float(ema200), 1)
        if l["close"] > ema200:
            score += 1
            indicators["Price>EMA200"] = True
        else:
            score -= 1
            indicators["Price>EMA200"] = False

    # ADX filter (trend strength)
    adx = l.get("adx")
    if pd.notna(adx) and adx > 25:
        indicators["ADX"] = round(float(adx), 1)
        indicators["趋势强度"] = "强"

    if score >= 2:
        signal, conf = "LONG", min(40 + abs(score) * 15, 95)
    elif score <= -2:
        signal, conf = "SHORT", min(40 + abs(score) * 15, 95)
    else:
        signal, conf = "HOLD", max(abs(score) * 20, 10)

    return {
        "strategy_name": "趋势跟踪",
        "category": "Trend",
        "signal": signal,
        "weight": weight,
        "score": score,
        "confidence": conf,
        "indicators": {k: v for k, v in indicators.items() if k not in ["趋势强度"]},
        "reasoning": f"趋势得分={score}/3, {'ADX强趋势' if adx and adx > 25 else '弱趋势'}"
    }


def _mean_reversion_strategy(df: pd.DataFrame) -> dict:
    """Mean Reversion: RSI + Bollinger Bands + Stochastic."""
    l = df.iloc[-1]
    indicators = {}
    score = 0
    weight = 20

    # RSI
    rsi = l.get("rsi_14")
    if pd.notna(rsi):
        indicators["RSI_14"] = round(float(rsi), 1)
        if rsi < 30:
            score += 2
        elif rsi < 40:
            score += 1
        elif rsi > 70:
            score -= 2
        elif rsi > 60:
            score -= 1

    # Bollinger Bands
    bb_upper = l.get("bb_upper")
    bb_lower = l.get("bb_lower")
    if pd.notna(bb_upper) and pd.notna(bb_lower):
        indicators["BB_Upper"] = round(float(bb_upper), 1)
        indicators["BB_Lower"] = round(float(bb_lower), 1)
        if l["close"] < bb_lower:
            score += 2
            indicators["BB位置"] = "突破下轨"
        elif l["close"] > bb_upper:
            score -= 2
            indicators["BB位置"] = "突破上轨"
        else:
            bb_pct = (l["close"] - bb_lower) / (bb_upper - bb_lower + 1e-10) * 100
            indicators["BB_%"] = round(bb_pct, 1)

    # Stochastic
    sk = l.get("stoch_k")
    sd = l.get("stoch_d")
    if pd.notna(sk):
        indicators["Stoch_K"] = round(float(sk), 1)
        if sk < 20 and sd < 20:
            score += 1
            indicators["Stoch"] = "超卖区"
        elif sk > 80 and sd > 80:
            score -= 1
            indicators["Stoch"] = "超买区"

    if score >= 3:
        signal, conf = "LONG", min(30 + abs(score) * 10, 90)
    elif score <= -3:
        signal, conf = "SHORT", min(30 + abs(score) * 10, 90)
    else:
        signal, conf = "HOLD", max(abs(score) * 15, 10)

    return {
        "strategy_name": "均值回归",
        "category": "Mean Reversion",
        "signal": signal,
        "weight": weight,
        "score": score,
        "confidence": conf,
        "indicators": {k: v for k, v in indicators.items()},
        "reasoning": f"RSI={indicators.get('RSI_14','?')}, Stoch={indicators.get('Stoch_K','?')}, 得分={score}"
    }


def _momentum_strategy(df: pd.DataFrame) -> dict:
    """Momentum: ROC + KST + Volume confirmation."""
    df_c = df.copy()
    roc5 = df_c["close"].pct_change(5) * 100
    roc10 = df_c["close"].pct_change(10) * 100
    l = df_c.iloc[-1]
    avg_vol = df_c["volume"].iloc[-20:].mean()
    vol_ratio = l["volume"] / avg_vol if avg_vol > 0 else 1

    indicators = {
        "ROC_5d": f"{roc5.iloc[-1]:.2f}%" if pd.notna(roc5.iloc[-1]) else "N/A",
        "ROC_10d": f"{roc10.iloc[-1]:.2f}%" if pd.notna(roc10.iloc[-1]) else "N/A",
        "量比": f"{vol_ratio:.2f}x",
    }

    score = 0
    weight = 20

    if roc10.iloc[-1] > 5 and vol_ratio > 1.2:
        score += 2
    elif roc10.iloc[-1] > 3:
        score += 1
    elif roc10.iloc[-1] < -5 and vol_ratio > 1.2:
        score -= 2
    elif roc10.iloc[-1] < -3:
        score -= 1

    # KST
    kst = l.get("kst")
    kst_sig = l.get("kst_signal")
    if pd.notna(kst) and pd.notna(kst_sig):
        indicators["KST"] = round(float(kst), 2)
        if kst > kst_sig:
            score += 1
            indicators["KST"] = "多头"
        else:
            score -= 1
            indicators["KST"] = "空头"

    if score >= 2:
        signal, conf = "LONG", min(30 + abs(score) * 12, 90)
    elif score <= -2:
        signal, conf = "SHORT", min(30 + abs(score) * 12, 90)
    else:
        signal, conf = "HOLD", max(abs(score) * 15, 10)

    return {
        "strategy_name": "动量",
        "category": "Momentum",
        "signal": signal,
        "weight": weight,
        "score": score,
        "confidence": conf,
        "indicators": indicators,
        "reasoning": f"10日涨跌={indicators.get('ROC_10d','?')}, 量比={indicators.get('量比','?')}, KST={indicators.get('KST','?')}"
    }


def _volume_flow_strategy(df: pd.DataFrame) -> dict:
    """Volume/Order Flow: OBV + CMF + Volume Profile."""
    l = df.iloc[-1]
    indicators = {}
    score = 0
    weight = 15

    # OBV trend
    obv = l.get("obv")
    obv_sma = l.get("obv_sma")
    if pd.notna(obv) and pd.notna(obv_sma):
        indicators["OBV_趋势"] = "高于均值" if obv > obv_sma else "低于均值"
        if obv > obv_sma:
            score += 1
        else:
            score -= 1

    # CMF (Chaikin Money Flow)
    cmf = l.get("cmf")
    if pd.notna(cmf):
        indicators["CMF"] = round(float(cmf), 3)
        if cmf > 0.1:
            score += 1
            indicators["CMF_解读"] = "资金流入"
        elif cmf < -0.1:
            score -= 1
            indicators["CMF_解读"] = "资金流出"
        else:
            indicators["CMF_解读"] = "中性"

    # Volume trend
    vol_20 = df["volume"].rolling(20).mean().iloc[-1]
    vol_5 = df["volume"].iloc[-5:].mean()
    if pd.notna(vol_20) and pd.notna(vol_5):
        ratio = vol_5 / vol_20
        indicators["5日均量/20日均量"] = round(ratio, 2)
        if ratio > 1.5:
            indicators["放量"] = True
        elif ratio < 0.5:
            indicators["缩量"] = True

    if score >= 2:
        signal, conf = "LONG", min(35 + abs(score) * 15, 85)
    elif score <= -2:
        signal, conf = "SHORT", min(35 + abs(score) * 15, 85)
    else:
        signal, conf = "HOLD", max(abs(score) * 12, 10)

    return {
        "strategy_name": "资金流/量价",
        "category": "Volume/Flow",
        "signal": signal,
        "weight": weight,
        "score": score,
        "confidence": conf,
        "indicators": indicators,
        "reasoning": f"OBV={'多头' if score > 0 else '空头' if score < 0 else '中性'}, CMF={indicators.get('CMF','?')}"
    }


def _volatility_breakout_strategy(df: pd.DataFrame) -> dict:
    """Volatility & Breakout: ATR + Chandelier Exit + ADX + MFI."""
    l = df.iloc[-1]
    indicators = {}
    score = 0
    weight = 10

    # ATR %
    atr = l.get("atr")
    close = l["close"]
    if pd.notna(atr) and close > 0:
        atr_pct = atr / close * 100
        indicators["ATR_%"] = round(atr_pct, 2)
        atr_avg = df["atr"].iloc[-50:].mean() if df["atr"].notna().sum() > 50 else atr
        if atr_pct > atr_avg / close * 100 * 1.5:
            indicators["波动率"] = "显著放大"
            score += 1 if close > l.get("sma_20", close) else -1
        else:
            indicators["波动率"] = "正常"

    # Chandelier Exit
    ch_long = l.get("chandelier_long")
    ch_short = l.get("chandelier_short")
    if pd.notna(ch_long) and pd.notna(ch_short):
        indicators["Chandelier_L"] = round(float(ch_long), 1)
        indicators["Chandelier_S"] = round(float(ch_short), 1)
        if close > ch_short:
            score += 1
            indicators["Chandelier"] = "在止损线上方"
        elif close < ch_long:
            score -= 1
            indicators["Chandelier"] = "跌破止损线"

    # ADX filter
    adx = l.get("adx")
    if pd.notna(adx) and adx > 25:
        indicators["ADX"] = round(float(adx), 1)
        score += 1 if l.get("plus_di", 0) > l.get("minus_di", 0) else -1

    # MFI (Money Flow Index) — volume-confirmed
    mfi = l.get("mfi_14")
    if pd.notna(mfi):
        indicators["MFI_14"] = round(float(mfi), 1)
        if mfi > 80:
            score -= 1.5
            indicators["MFI"] = "超买(资金流出)"
        elif mfi > 60:
            score -= 0.5
            indicators["MFI"] = "偏强(警惕)"
        elif mfi < 20:
            score += 1.5
            indicators["MFI"] = "超卖(资金流入)"
        elif mfi < 40:
            score += 0.5
            indicators["MFI"] = "偏弱(关注)"

    if score >= 2:
        signal, conf = "LONG", min(40 + abs(score) * 15, 90)
    elif score <= -2:
        signal, conf = "SHORT", min(40 + abs(score) * 15, 90)
    else:
        signal, conf = "HOLD", max(abs(score) * 12, 10)

    return {
        "strategy_name": "波动率/突破",
        "category": "Vol/Breakout",
        "signal": signal,
        "weight": weight,
        "score": score,
        "confidence": conf,
        "indicators": indicators,
        "reasoning": f"ATR%={indicators.get('ATR_%','?')}, Chandelier={'上方' if score > 0 else '下方' if score < 0 else '中'}, MFI={indicators.get('MFI_14','?')}"
    }


def _market_structure_strategy(df: pd.DataFrame) -> dict:
    """Market Structure: Higher highs/Lower lows + Price position relative to VWAP."""
    l = df.iloc[-1]
    indicators = {}
    score = 0
    weight = 10

    # Higher High / Lower Low pattern
    highs = df["high"].iloc[-20:].values
    lows = df["low"].iloc[-20:].values
    if len(highs) >= 10:
        recent_high = highs[-5:].max()
        prior_high = highs[:-5].max()
        recent_low = lows[-5:].min()
        prior_low = lows[:-5].min()

        if recent_high > prior_high:
            indicators["HH"] = True
            score += 1
        if recent_low > prior_low:
            indicators["HL"] = True
            score += 1
        if recent_high < prior_high:
            score -= 1
            indicators["LH"] = True
        if recent_low < prior_low:
            score -= 1
            indicators["LL"] = True

    # VWAP position
    vwap = l.get("vwap")
    if pd.notna(vwap):
        indicators["VWAP"] = round(float(vwap), 1)
        if l["close"] > vwap:
            score += 1
            indicators["Price_vs_VWAP"] = "上方"
        else:
            score -= 1
            indicators["Price_vs_VWAP"] = "下方"

    if score >= 2:
        signal, conf = "LONG", min(40 + score * 15, 85)
    elif score <= -2:
        signal, conf = "SHORT", min(40 + abs(score) * 15, 85)
    else:
        signal, conf = "HOLD", max(abs(score) * 15, 10)

    return {
        "strategy_name": "市场结构",
        "category": "Structure",
        "signal": signal,
        "weight": weight,
        "score": score,
        "confidence": conf,
        "indicators": indicators,
        "reasoning": f"结构得分={score}, VWAP={'上方' if l.get('close',0) > (vwap or 0) else '下方'}"
    }


def _trend_enhanced_strategy(df: pd.DataFrame) -> dict:
    """Enhanced Trend: Supertrend + Ichimoku + VWMA confluence."""
    l = df.iloc[-1]
    indicators = {}
    score = 0
    weight = 15

    # Supertrend direction
    st_dir = l.get("supertrend_direction")
    if st_dir == 1:
        score += 2
        indicators["Supertrend"] = "多头"
    elif st_dir == -1:
        score -= 2
        indicators["Supertrend"] = "空头"
    else:
        indicators["Supertrend"] = "未知"

    # Ichimoku: price vs cloud
    senkou_a = l.get("ichimoku_senkou_a")
    senkou_b = l.get("ichimoku_senkou_b")
    if pd.notna(senkou_a) and pd.notna(senkou_b):
        cloud_mid = (senkou_a + senkou_b) / 2
        if l["close"] > max(senkou_a, senkou_b):
            score += 2
            indicators["Ichimoku"] = "云上(强多)"
        elif l["close"] > cloud_mid:
            score += 1
            indicators["Ichimoku"] = "云上方(偏多)"
        elif l["close"] < min(senkou_a, senkou_b):
            score -= 2
            indicators["Ichimoku"] = "云下(强空)"
        else:
            indicators["Ichimoku"] = "云中(震荡)"

    # VWMA vs SMA
    vwma = l.get("vwma_20")
    sma20 = l.get("sma_20")
    close = l["close"]
    if pd.notna(vwma) and pd.notna(sma20):
        indicators["VWMA_20"] = round(float(vwma), 1)
        if close > vwma and vwma > sma20:
            score += 1
            indicators["VW排列"] = "多头(VWMA>SMA)"
        elif close < vwma and vwma < sma20:
            score -= 1
            indicators["VW排列"] = "空头(VWMA<SMA)"
        elif close > vwma:
            score += 0.5
            indicators["VW排列"] = "价>VWMA"
        else:
            score -= 0.5
            indicators["VW排列"] = "价<VWMA"

    if score >= 3:
        signal, conf = "LONG", min(40 + abs(score) * 12, 95)
    elif score <= -3:
        signal, conf = "SHORT", min(40 + abs(score) * 12, 95)
    else:
        signal, conf = "HOLD", max(abs(score) * 15, 10)

    return {
        "strategy_name": "趋势增强",
        "category": "Trend+",
        "signal": signal,
        "weight": weight,
        "score": score,
        "confidence": conf,
        "indicators": indicators,
        "reasoning": f"Supertrend={indicators.get('Supertrend','?')}, Ichimoku={indicators.get('Ichimoku','?')}, VW排列={indicators.get('VW排列','?')}, 得分={score}"
    }


def _reversal_strategy(df: pd.DataFrame) -> dict:
    """Reversal Detection: Fisher + Williams %R + CCI + Donchian."""
    l = df.iloc[-1]
    indicators = {}
    score = 0
    weight = 15

    # Fisher Transform
    fisher = l.get("fisher")
    fish_sig = l.get("fisher_signal")
    if pd.notna(fisher):
        indicators["Fisher"] = round(float(fisher), 3)
        if fisher < -2:
            score += 2
            indicators["Fisher_解读"] = "严重超卖(反转看多)"
        elif fisher < -1:
            score += 1
            indicators["Fisher_解读"] = "超卖区"
        elif fisher > 2:
            score -= 2
            indicators["Fisher_解读"] = "严重超买(反转看空)"
        elif fisher > 1:
            score -= 1
            indicators["Fisher_解读"] = "超买区"
        else:
            indicators["Fisher_解读"] = "中性"
        # Crossover detection
        if pd.notna(fish_sig):
            if fish_sig < fisher and fisher < 0:
                score += 1
                indicators["Fisher_cross"] = "金叉"
            elif fish_sig > fisher and fisher > 0:
                score -= 1
                indicators["Fisher_cross"] = "死叉"

    # Williams %R
    wr = l.get("williams_r")
    if pd.notna(wr):
        indicators["Williams_%R"] = round(float(wr), 1)
        if wr < -80:
            score += 2
            indicators["Williams_解读"] = "超卖(潜在反弹)"
        elif wr < -50:
            score += 0.5
        elif wr > -20:
            score -= 2
            indicators["Williams_解读"] = "超买(潜在回调)"
        elif wr > -50:
            score -= 0.5

    # CCI
    cci = l.get("cci_20")
    if pd.notna(cci):
        indicators["CCI_20"] = round(float(cci), 1)
        if cci < -200:
            score += 2
            indicators["CCI_解读"] = "深超卖"
        elif cci < -100:
            score += 1
            indicators["CCI_解读"] = "超卖"
        elif cci > 200:
            score -= 2
            indicators["CCI_解读"] = "深超买"
        elif cci > 100:
            score -= 1
            indicators["CCI_解读"] = "超买"

    # Donchian Channel breakout/reversal
    dc_high = l.get("donchian_high_20")
    dc_low = l.get("donchian_low_20")
    close = l["close"]
    if pd.notna(dc_high) and pd.notna(dc_low):
        indicators["Donchian_H"] = round(float(dc_high), 1)
        indicators["Donchian_L"] = round(float(dc_low), 1)
        dc_range = dc_high - dc_low
        if dc_range > 0:
            dc_pos = (close - dc_low) / dc_range
            indicators["Donchian_位置"] = f"{dc_pos:.1%}"
            # Near bottom = potential reversal up
            if dc_pos < 0.15:
                score += 1.5
                indicators["Donchian_解读"] = "接近下轨(超卖反弹)"
            elif dc_pos > 0.85:
                score -= 1.5
                indicators["Donchian_解读"] = "接近上轨(超买回调)"

    if score >= 4:
        signal, conf = "LONG", min(35 + abs(score) * 12, 92)
    elif score <= -4:
        signal, conf = "SHORT", min(35 + abs(score) * 12, 92)
    else:
        signal, conf = "HOLD", max(abs(score) * 12, 10)

    return {
        "strategy_name": "均值反转",
        "category": "Reversal",
        "signal": signal,
        "weight": weight,
        "score": score,
        "confidence": conf,
        "indicators": indicators,
        "reasoning": f"Fisher={indicators.get('Fisher','?')}({indicators.get('Fisher_解读','?')}), Williams={indicators.get('Williams_%R','?')}, CCI={indicators.get('CCI_20','?')}, 得分={score}"
    }


# All strategies
_STRATEGIES = [
    _trend_strategy,
    _trend_enhanced_strategy,
    _mean_reversion_strategy,
    _momentum_strategy,
    _volume_flow_strategy,
    _volatility_breakout_strategy,
    _market_structure_strategy,
    _reversal_strategy,
]


def analyze_ta(asset: str, daily_df: pd.DataFrame) -> tuple:
    """Run full TA analysis. Returns (SignalResult, list[detail_dicts])."""
    if daily_df is None or daily_df.empty:
        from src.state import SignalResult
        return SignalResult(signal="HOLD", confidence=0, reasoning="无数据"), []

    df = _compute_all_indicators(daily_df)
    details = [fn(df) for fn in _STRATEGIES]

    # Weighted signal fusion with dynamic weights from WeightAdjuster
    signal_map = {"LONG": 1, "HOLD": 0, "SHORT": -1}
    weighted_sum = 0
    weight_adjuster = get_weight_adjuster()

    # Update each detail with dynamic weight
    for d in details:
        strategy_name = d["strategy_name"].lower()
        # Map strategy names to weight_adjuster keys
        # trend, mean_reversion, momentum, volume_flow, volatility_breakout, market_structure, trend_enhanced, reversal
        if "trend" in strategy_name and "enhanced" not in strategy_name:
            weight_key = "trend"
        elif "mean" in strategy_name:
            weight_key = "mean_reversion"
        elif "momentum" in strategy_name:
            weight_key = "momentum"
        elif "volume" in strategy_name:
            weight_key = "volume_flow"
        elif "volatility" in strategy_name or "breakout" in strategy_name:
            weight_key = "volatility_breakout"
        elif "market" in strategy_name or "structure" in strategy_name:
            weight_key = "market_structure"
        elif "trend" in strategy_name and "enhanced" in strategy_name:
            weight_key = "trend_enhanced"
        elif "reversal" in strategy_name:
            weight_key = "reversal"
        else:
            weight_key = strategy_name

        # Get dynamic weight
        dynamic_weight = weight_adjuster.get_ta_weight(weight_key)
        d["weight"] = dynamic_weight
        d["weight_key"] = weight_key

    total_weight = sum(d["weight"] for d in details)

    for d in details:
        sig_val = signal_map[d["signal"]]
        conf_scale = d["confidence"] / 100  # scale by strategy's own confidence
        weighted_sum += sig_val * d["weight"] * conf_scale

    # Normalize by total weight
    if total_weight > 0:
        normalized = weighted_sum / total_weight
    else:
        normalized = 0

    # Signal classification with hysteresis buffer
    if normalized > 0.15:
        signal = "LONG"
        confidence = min(int(abs(normalized) * 100), 85)
    elif normalized < -0.15:
        signal = "SHORT"
        confidence = min(int(abs(normalized) * 100), 85)
    else:
        signal = "HOLD"
        confidence = max(int((1 - abs(normalized)) * 40), 10)

    long_n = sum(1 for d in details if d["signal"] == "LONG")
    short_n = sum(1 for d in details if d["signal"] == "SHORT")
    hold_n = len(details) - long_n - short_n

    # ATR-based dynamic stop loss: adapts to volatility, confidence, and key support/resistance levels.

    # --- Stop loss stop_loss (multi-factor):
    # 1. Base multiplier from current volatility regime:
    #    - High vol (ATR% > 2x avg): wider stops needed to avoid noise.
    #    - Normal vol: standard multiplier.
    #    - Low vol (ATR% < 0.5x avg): tighter stops, less noise.
    # 2. Confidence:
    #    - High confidence (>60%): can afford tighter stop (signal is strong).
    #    - Low confidence (<35%): wider stop (more uncertainty).
    # 3. Key support/resistance overlay:
    #    - LONG: stop below nearest of (BB_lower, Chandelier_long, SMA_50, Donchian_low_20).
    #    - SHORT: stop above nearest of (BB_upper, Chandelier_short, SMA_50, Donchian_high_20).

    atr = df.iloc[-1].get("atr")
    stop_loss = 0
    if pd.notna(atr) and atr > 0:
        close = float(df.iloc[-1]["close"])
        atr_val = float(atr)
        atr_pct = atr_val / close if close > 0 else 0.02

        # Volatility regime: compare current ATR% to 50-day average
        atr_series = df["atr"]
        atr_avg50 = float(atr_series.iloc[-50:].mean()) if atr_series.notna().sum() >= 50 else atr_val
        vol_ratio = atr_val / atr_avg50 if atr_avg50 > 0 else 1.0

        # Base multiplier depends on volatility regime
        if vol_ratio > 2.0:
            # Extreme volatility → very wide stops
            base_mult = 6.0
        elif vol_ratio > 1.5:
            base_mult = 4.5
        elif vol_ratio > 0.8:
            base_mult = 3.0
        else:
            # Low vol → tighter stops
            base_mult = 2.0

        # Confidence adjustment
        if confidence >= 65:
            # High confidence → can tighten stop slightly
            base_mult *= 0.85
        elif confidence >= 50:
            base_mult *= 0.95
        elif confidence < 35:
            # Low confidence → widen stop (uncertainty)
            base_mult *= 1.2

        # Clamp multiplier
        base_mult = max(1.5, min(base_mult, 8.0))

        # --- Support/resistance overlay ---
        # Collect candidate levels from existing indicators
        levels = []

        # ATR-based level
        atr_level = atr_val * base_mult
        levels.append(("ATR_dynamic", atr_level))

        # Bollinger Band distance
        bb_lower = df.iloc[-1].get("bb_lower")
        bb_upper = df.iloc[-1].get("bb_upper")
        if pd.notna(bb_lower):
            dist_bb_lower = close - float(bb_lower)
            if dist_bb_lower > 0 and dist_bb_lower < atr_level * 3:
                levels.append(("BB_lower", dist_bb_lower))
        if pd.notna(bb_upper):
            dist_bb_upper = float(bb_upper) - close
            if dist_bb_upper > 0 and dist_bb_upper < atr_level * 3:
                levels.append(("BB_upper", dist_bb_upper))

        # Chandelier Exit
        ch_long = df.iloc[-1].get("chandelier_long")
        ch_short = df.iloc[-1].get("chandelier_short")
        if pd.notna(ch_long):
            dist_ch = close - float(ch_long)
            if dist_ch > 0 and dist_ch < atr_level * 3:
                levels.append(("Chandelier_L", dist_ch))
        if pd.notna(ch_short):
            dist_ch = float(ch_short) - close
            if dist_ch > 0 and dist_ch < atr_level * 3:
                levels.append(("Chandelier_S", dist_ch))

        # Donchian Channel
        dc_low = df.iloc[-1].get("donchian_low_20")
        dc_high = df.iloc[-1].get("donchian_high_20")
        if pd.notna(dc_low):
            dist_dc = close - float(dc_low)
            if dist_dc > 0 and dist_dc < atr_level * 3:
                levels.append(("Donchian_L", dist_dc))
        if pd.notna(dc_high):
            dist_dc = float(dc_high) - close
            if dist_dc > 0 and dist_dc < atr_level * 3:
                levels.append(("Donchian_H", dist_dc))

        # Compute final stop loss distance
        if signal == "LONG":
            # Use the most conservative (largest distance) among reasonable levels,
            # but no less than ATR×1.5 to avoid noise stop-outs.
            valid_long_levels = [d for _, d in levels if d > 0]
            if valid_long_levels:
                stop_dist = max(max(valid_long_levels), atr_val * 1.5)
            else:
                stop_dist = atr_val * base_mult
            # Asset-specific stop-loss clamps (v2.0: asset names are like "BTCUSDT", "AAPLUSDT")
            # Map asset to category for stop-loss percentage bounds
            if asset.startswith("BTC"):
                min_pct, max_pct = 0.05, 0.25
            elif asset.startswith("XAU"):
                min_pct, max_pct = 0.03, 0.18
            else:
                # TradFi stocks: tighter stops (lower volatility than crypto)
                min_pct, max_pct = 0.03, 0.15
            stop_dist = max(stop_dist, close * min_pct)
            stop_dist = min(stop_dist, close * max_pct)
            stop_loss = round(close - stop_dist, 2)

        elif signal == "SHORT":
            valid_short_levels = [d for _, d in levels if d > 0]
            if valid_short_levels:
                stop_dist = max(max(valid_short_levels), atr_val * 1.5)
            else:
                stop_dist = atr_val * base_mult
            # v2.0: asset-specific stop-loss clamps (same as LONG side)
            if asset.startswith("BTC"):
                min_pct, max_pct = 0.05, 0.25
            elif asset.startswith("XAU"):
                min_pct, max_pct = 0.03, 0.18
            else:
                min_pct, max_pct = 0.03, 0.15
            stop_dist = max(stop_dist, close * min_pct)
            stop_dist = min(stop_dist, close * max_pct)
            stop_loss = round(close + stop_dist, 2)

    from src.state import SignalResult
    n_strat = len(details)
    fused_reasoning = f"{n_strat}策略: {long_n}多/{short_n}空/{hold_n}持 | 归一化得分={normalized:.3f}"

    return (
        SignalResult(signal=signal, confidence=confidence, reasoning=fused_reasoning, stop_loss=stop_loss),
        details,
    )


def analyze_ta_multi(market_data: dict) -> dict[str, tuple]:
    """v2.0: Run TA analysis on all 11 assets.

    Returns: {asset: (SignalResult, list[detail_dicts])}
    """
    results = {}
    for asset, data in market_data.items():
        if asset == "fear_greed" or data is None:
            continue
        daily_df = data.get("daily")
        if daily_df is None or daily_df.empty:
            from src.state import SignalResult
            results[asset] = (SignalResult(signal="HOLD", confidence=0, reasoning="无数据"), [])
            continue
        # Pass asset name for asset-specific stop-loss clamps
        results[asset] = analyze_ta(asset, daily_df)
    return results


def ta_agent(state: dict) -> dict:
    """v2.0 LangGraph node: multi-asset TA analysis."""
    mkt = state["market_data"]
    results = analyze_ta_multi(mkt)

    # Build per-asset output dict
    asset_results = {}
    for asset, (sig_result, details) in results.items():
        asset_results[asset] = {
            "ta": sig_result,
            "ta_details": details,
        }

    # v1.x compat: map BTC/XAUUSDT
    btc_ta = results.get("BTCUSDT", (None, None))[0]
    xau_ta = results.get("XAUUSDT", (None, None))[0]
    btc_det = results.get("BTCUSDT", (None, None))[1]
    xau_det = results.get("XAUUSDT", (None, None))[1]

    return {
        "asset_results": asset_results,
        "ta_btc": btc_ta,
        "ta_xauusd": xau_ta,
        "ta_btc_details": btc_det,
        "ta_xauusd_details": xau_det,
    }

# -*- coding: utf-8 -*-
"""
巴东 xlsx / 南京 xls → 统一长表 CSV 转换脚本
=================================================

产物格式（与 data/bacong_dataset.py 的期望完全一致）：
    timestamp, pv_id, power_kw, irradiance_wm2, capacity_kw

用法（在 pv_virtual_collection_v4 目录内运行）：
    # 两个数据集都转
    python data/build_dataset_csv.py
    # 只转巴东 / 只转南京
    python data/build_dataset_csv.py --only badong
    python data/build_dataset_csv.py --only nanjing
    # 指定数据路径（服务器上路径不同时）
    python data/build_dataset_csv.py --badong-root /data/巴东 --nanjing-root /data/南京/各电站功率

默认输出（= 本文件所在目录，即 data/）：
    data/bacong_pv.csv
    data/nanjing_pv.csv
然后改 configs/default.yaml 的 data.source: bacong、data.bacong.csv_path 即可训练。

依赖：numpy, pandas（读 xlsx 用标准库 zipfile/XML，无需 openpyxl；读 xls 需要 xlrd）
服务器：pip install xlrd   （转换阶段才需要，训练阶段只需要 pandas 读 CSV）

⚠️ 需要你向论文作者确认的口径（脚本已做成参数/配置，默认值见 CONFIG）：
  1. 功率重建：P = √3 × U × I × cosφ，默认 U=380V、cosφ=1.0（按三相电流均值）。
     如作者用的是别的电压/公式，改 CONFIG["voltage_v"] / ["cos_phi"]。
  2. 站容量：默认 auto = 每站观测最大功率×1.1（训练归一化最稳）；
     若作者确认"一个站 = 一台 50kW 逆变器"，建议 capacity_mode: rated_sum 或 fixed。
  3. 辐照：巴东只有约 15-23/110 站有真实辐照，默认用晴空模型补缺（lat=31.04，巴东县）；
     南京完全没有辐照，默认全部用晴空模型（lat=32.06）。
  4. 南京时间戳：默认 2018-03-01 00:00 起（306 天 × 96 列），单位默认 W（自动转 kW）。
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 可调配置（按需修改，均为文档化的默认值）
# ---------------------------------------------------------------------------
CONFIG = {
    "freq_min": 15,                       # 目标时间分辨率（分钟），代码硬编码假设 15
    "keep_window": (495, 1080),           # 保留的日内窗口（分钟，08:15~18:00，论文口径）；
                                          # 设为 None 则保留全天（夜间补0）。论文窗口可避免
                                          # 日落/日出边界"有功率但辐照≈0"的重采样伪影
    "voltage_v": 380.0,                   # 三相线电压 U，电流→功率：P=√3·U·I·cosφ
    "cos_phi": 1.0,                       # 功率因数
    "capacity_mode": "auto",              # auto=每站max×1.1 | fixed=全站统一
    "capacity_fixed_kw": 50.0,            # capacity_mode=fixed 时的容量（如作者确认单站50kW）
    "min_days_per_station": 40,           # 巴东：站最少有数据天数（文件>19KB），低于则丢弃
    "step_gap_limit": 4,                  # 15min 级插值最大跨距（步，4=1h）
    "day_gap_limit_days": 15,              # 整日缺失时按"同日时段"跨天插值最大跨距（天）
    "interp_method": "linear",            # 插值方法：linear=线性（默认，与历史口径一致）| pchip=保形三次
    "night_fill_zero": True,              # 夜间（晴空辐照≤阈值）功率补 0
    "night_zero_force": True,             # 凡辐照<阈值一律把功率置0（与代码 night_mask 完全自洽；
                                          # 消除冬季边界"辐照≈0但逆变器仍发电"的源数据矛盾）
    "irradiance_threshold_wm2": 5.0,      # 与代码 night_mask = irradiance < 5.0 一致
    "irradiance_fill": "clear_sky",       # clear_sky=缺辐照用晴空模型补 | era5=用ERA5再分析补 | real_only=缺则0(不建议)
    "era5_csv": "data/era5_badong_shortwave.csv",  # irradiance_fill=era5 时的逐时短波辐射 CSV(time, shortwave_radiation_wm2)
    "badong_lat": 31.04,                  # 巴东县中心纬度（晴空模型用）
    "nanjing_lat": 32.06,                 # 南京纬度（晴空模型用）
    "nanjing_start": "2018-03-01",        # 南京时间轴起点（306 天 → 2018-12-31）
    "nanjing_unit": "W",                  # 南京原始数值单位（W|kW），统一转成 kW
    "nanjing_stations": None,             # None=全部38个；或 ["DPV1","DPV5",...]
    "drop_days_below_coverage": 0.0,      # 全局：当天有效站占比低于该值的日丢弃（0=关）
    "badong_coverage_size_threshold": 19000,  # 站筛选用的"有数据日"文件大小阈值（本数据集已校准）
    "badong_out_name": "bacong_pv.csv",   # 巴东输出文件名（PCHIP 对照实验可设为 bacong_pv_pchip.csv，不覆盖默认产物）
}

_XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


# ---------------------------------------------------------------------------
# xlsx 读取（标准库，兼容 inlineStr 字符串数值，无需 openpyxl）
# ---------------------------------------------------------------------------
def _cell_val(c_el):
    v_el = c_el.find(_XLSX_NS + "v")
    if v_el is not None and v_el.text is not None:
        return v_el.text
    is_el = c_el.find(_XLSX_NS + "is")
    if is_el is not None:
        return "".join(t.text or "" for t in is_el.iter(_XLSX_NS + "t"))
    return ""


def read_xlsx_rows(path):
    """返回行列表（每行是 str 列表），含表头。"""
    with zipfile.ZipFile(path) as z:
        sheet = sorted(n for n in z.namelist()
                       if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
        if not sheet:
            return []
        root = ET.fromstring(z.read(sheet[0]))
        rows = []
        for row_el in root.iter(_XLSX_NS + "row"):
            cells = {}
            for c_el in row_el.iter(_XLSX_NS + "c"):
                ref = c_el.get("r") or ""
                m = re.match(r"([A-Z]+)(\d+)", ref)
                if not m:
                    continue
                ci = 0
                for ch in m.group(1):
                    ci = ci * 26 + (ord(ch) - 64)
                ci -= 1
                cells[ci] = _cell_val(c_el)
            if cells:
                maxc = max(cells) + 1
                rows.append([cells.get(i, "") for i in range(maxc)])
        return rows


# ---------------------------------------------------------------------------
# 晴空模型（与 data/synthetic_dataset.py 同款公式）
# ---------------------------------------------------------------------------
def _solar_altitude(lat_deg, day_of_year, hour_local):
    lat = np.deg2rad(lat_deg)
    decl = np.deg2rad(23.45 * np.sin(np.deg2rad(360.0 / 365.0 * (284 + day_of_year))))
    ha = np.deg2rad(15.0 * (hour_local - 12.0))
    sin_alt = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    return np.rad2deg(np.arcsin(np.clip(sin_alt, -1, 1)))


def clear_sky_irradiance(timestamps: pd.DatetimeIndex, lat_deg: float) -> np.ndarray:
    hours = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60.0
    doy = timestamps.dayofyear.to_numpy()
    alt = _solar_altitude(lat_deg, doy, hours)
    I0 = 1361.0
    return np.clip(I0 * np.sin(np.deg2rad(np.clip(alt, 0, 90))), 0, None) * 0.75


def load_era5_series(csv_path, timestamps, cfg):
    """读 ERA5(Open-Meteo) 逐时短波辐射 CSV → 重采样到 freq_min → 与 timestamps 对齐（ffill）。"""
    er = pd.read_csv(csv_path, parse_dates=["time"])
    er = er.set_index("time")["shortwave_radiation_wm2"].astype(float).sort_index()
    idx = pd.date_range(er.index.min(), er.index.max(), freq=f"{cfg['freq_min']}min")
    er = er.reindex(idx, method="ffill")
    return er.reindex(timestamps, method="ffill")


# ---------------------------------------------------------------------------
# 通用清洗：步级插值 → 夜间补0 → 整日缺失跨天插值 → 仍缺则记录
# ---------------------------------------------------------------------------
def _pchip_interp(series: pd.Series, max_gap: int) -> pd.Series:
    """保形三次插值（PCHIP）填补缺失。

    与线性档严格共用"填哪些点"的决定：先跑一遍线性插值，取它实际填充的
    位置作为掩码，再把这些位置的取值换成 PCHIP 结果。这样两档实验的缺失
    覆盖范围（含首尾端点外推、缺口长度上限）完全一致，唯一变量是插值形状。

    另外 scipy 的 PchipInterpolator 默认会外推，pandas 对序列首尾缺口做三次
    外推会产生量级离谱的值（实测出现过 -2.8e8 kW）。因此先用端点值补齐首尾
    短缺口（受 max_gap 约束），只在内部区间做 PCHIP 内插，不外推。
    """
    lin = series.interpolate(method="linear", limit=max_gap, limit_direction="both")
    fill_mask = series.isna() & lin.notna()
    if not fill_mask.any():
        return lin

    s = series.ffill(limit=max_gap).bfill(limit=max_gap)
    pch = s.copy()
    if s.notna().any() and not s.notna().all():
        first, last = s.first_valid_index(), s.last_valid_index()
        pch.loc[first:last] = s.loc[first:last].interpolate(
            method="pchip", limit=max_gap, limit_direction="both")

    out = lin.copy()
    use = fill_mask & pch.notna() & np.isfinite(pch)
    out[use] = pch[use]
    return out


def _interp_series(series: pd.Series, cfg, max_gap: int, force_method: str = None) -> pd.Series:
    """按 cfg['interp_method'] 选择线形插值或 PCHIP 保形插值。"""
    method = force_method or cfg.get("interp_method", "linear")
    if method == "pchip":
        return _pchip_interp(series, max_gap)
    return series.interpolate(method="linear", limit=max_gap, limit_direction="both")


def fill_series(s: pd.Series, cfg, force_method: str = None) -> pd.Series:
    """s: 按时间排序、DatetimeIndex、float（可能全 NaN）。返回无 NaN 的序列。"""
    out = s.copy()
    # 1) 15min 级短间隙插值（含两端）：linear 或 pchip
    if out.notna().any():
        out = _interp_series(out, cfg, cfg["step_gap_limit"], force_method=force_method)
    return out


def fill_daily_gaps(df: pd.DataFrame, value_col: str, cfg) -> pd.DataFrame:
    """对整日缺失的站，按'同日时段'跨天插值（limit=day_gap_limit_days）：linear 或 pchip。"""
    out = df.copy()
    # 时间-日-时段
    out["_day"] = out.index.date
    out["_tod"] = out.index.strftime("%H:%M")
    for tod, g in out.groupby("_tod"):
        day_series = g[value_col]
        if day_series.notna().all():
            continue
        filled = _interp_series(day_series, cfg, cfg["day_gap_limit_days"])
        out.loc[g.index, value_col] = filled
    out = out.drop(columns=["_day", "_tod"])
    return out


# ---------------------------------------------------------------------------
# 巴东
# ---------------------------------------------------------------------------
_INV_BASE = {1: 1, 2: 5, 3: 9, 4: 13}   # 逆变器k的"额定有功功率"列索引（0-based）
_CURR_OFF = (1, 2, 3)                    # 该列之后的 A/B/C 相电流偏移
_IRR_COL = 17                            # 气象站6[总辐射1瞬时值]
_SQRT3 = np.sqrt(3.0)


def parse_badong_day(path, cfg):
    """解析一个巴东日文件 → (times[], power_kw[], irr[])（5 分钟粒度，缺值=NaN）。"""
    rows = read_xlsx_rows(path)
    if len(rows) <= 1:
        return [], [], []
    times, power, irr = [], [], []
    for r in rows[1:]:
        if len(r) < 18 or not str(r[0]).strip():
            continue
        try:
            t = pd.to_datetime(str(r[0]).strip())
        except Exception:
            continue
        p = 0.0
        any_cur = False
        for k, base in _INV_BASE.items():
            currs = []
            for off in _CURR_OFF:
                if base + off < len(r):
                    v = str(r[base + off]).strip()
                    if v:
                        try:
                            currs.append(float(v))
                        except ValueError:
                            pass
            if currs:
                p += _SQRT3 * cfg["voltage_v"] * float(np.mean(currs)) * cfg["cos_phi"] / 1000.0
                any_cur = True
        if not any_cur:
            continue                       # 该时刻整站无电流数据 → 该行视为缺失
        iv = str(r[_IRR_COL]).strip() if _IRR_COL < len(r) else ""
        irr.append(float(iv) if iv else np.nan)
        times.append(t)
        power.append(p)
    return times, power, irr


def build_badong(cfg, root, out_dir, min_days, stations_limit):
    if not os.path.isdir(root):
        print(f"[badong] 目录不存在，跳过：{root}")
        return None
    station_dirs = sorted(d for d in os.listdir(root)
                          if os.path.isdir(os.path.join(root, d)))
    print(f"[badong] 共 {len(station_dirs)} 个电站目录")

    # 1) 站筛选：有数据天数（文件大小阈值，已对本数据集校准）
    data_days = []
    for st in station_dirs:
        d = os.path.join(root, st)
        cnt = sum(1 for f in os.listdir(d)
                  if f.endswith(".xlsx") and
                  os.path.getsize(os.path.join(d, f)) > cfg["badong_coverage_size_threshold"])
        data_days.append((st, cnt))
    kept = [(st, n) for st, n in data_days if n >= min_days]
    kept.sort(key=lambda x: -x[1])
    # 可选：按白名单锁定站集合（对照实验时保证两档数据基础完全一致）
    wl = cfg.get("station_whitelist")
    if wl:
        wl_set = set(wl)
        kept = [(st, n) for st, n in kept if st in wl_set]
        print(f"[badong] 应用站白名单：{len(wl)} 个请求，命中 {len(kept)} 个")
    if stations_limit:
        kept = kept[:stations_limit]
    print(f"[badong] 有数据天数≥{min_days} 的站：{len(kept)} 个（"
          + ", ".join(f"{st}≈{n}天" for st, n in kept[:6]) + ("..." if len(kept) > 6 else "") + ")")

    if not kept:
        print("[badong] 没有站通过筛选，请调低 --min-days")
        return None

    # 2) 逐站解析 → 15min 网格 → 清洗
    day_grid = pd.date_range("2022-01-01 00:00", "2022-04-15 23:45", freq=f"{cfg['freq_min']}min")

    frames = []
    stats = []
    for st, _n in kept:
        sdir = os.path.join(root, st)
        day_parts = []
        for f in sorted(os.listdir(sdir)):
            if not f.endswith(".xlsx"):
                continue
            p = os.path.join(sdir, f)
            if os.path.getsize(p) <= 18500:     # 空日直接跳过，加快
                continue
            ts, pw, ir = parse_badong_day(p, cfg)
            if not ts:
                continue
            day_parts.append(pd.DataFrame({"power_kw": pw, "irradiance": ir}, index=ts))
        if not day_parts:
            print(f"[badong]  {st}: 无任何可解析数据，丢弃")
            continue
        df = pd.concat(day_parts)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        # 5min → 15min 均值重采样
        df = df.resample(f"{cfg['freq_min']}min").mean()
        df = df.reindex(day_grid)
        # 论文口径的日内窗口截取（默认 08:15~18:00，避免日落/日出边界伪影）
        if cfg["keep_window"]:
            tod = df.index.hour * 60 + df.index.minute
            df = df[(tod >= cfg["keep_window"][0]) & (tod <= cfg["keep_window"][1])]
        cs = clear_sky_irradiance(df.index, cfg["badong_lat"])
        night = cs <= cfg["irradiance_threshold_wm2"]
        era5_irr = None
        if cfg["irradiance_fill"] == "era5":
            era5_irr = load_era5_series(cfg["era5_csv"], df.index, cfg)
        # 步级插值
        df["power_kw"] = fill_series(df["power_kw"], cfg)
        # 辐照固定用线性插值：对照实验只改功率的插值形状，避免辐照口径连带变化
        df["irradiance"] = fill_series(df["irradiance"], cfg, force_method="linear")
        # 夜间补 0（仅保留全天模式时有效）
        if cfg["night_fill_zero"]:
            df.loc[night, "power_kw"] = df.loc[night, "power_kw"].fillna(0.0)
        # 整日缺失跨天插值
        df = fill_daily_gaps(df, "power_kw", cfg)
        df["irradiance"] = df["irradiance"].astype(float)
        # 辐照兜底：仍缺 → ERA5 或 晴空 或 0
        if cfg["irradiance_fill"] == "clear_sky":
            df["irradiance"] = df["irradiance"].fillna(pd.Series(cs, index=df.index))
        elif cfg["irradiance_fill"] == "era5":
            if era5_irr is not None:
                df["irradiance"] = df["irradiance"].fillna(era5_irr)
            n_miss_irr = int(df["irradiance"].isna().sum())
            if n_miss_irr:
                df["irradiance"] = df["irradiance"].fillna(pd.Series(cs, index=df.index))
            n_miss_irr = int(df["irradiance"].isna().sum())
            if n_miss_irr:
                print(f"[badong]  {st}: irradiance 仍有 {n_miss_irr} 个缺失，按 0 填充")
                df["irradiance"] = df["irradiance"].fillna(0.0)
        else:
            n_miss_irr = int(df["irradiance"].isna().sum())
            if n_miss_irr:
                print(f"[badong]  {st}: irradiance 仍有 {n_miss_irr} 个缺失，按 0 填充")
            df["irradiance"] = df["irradiance"].fillna(0.0)
        # 夜间功率强制为 0（用最终 irradiance 判定，与代码 night_mask = irradiance < 5.0 自洽）
        if cfg["night_zero_force"]:
            df.loc[df["irradiance"] <= cfg["irradiance_threshold_wm2"], "power_kw"] = 0.0
        # 容量
        cap = station_capacity(df, st, cfg)
        if cap is None or cap <= 0:
            print(f"[badong]  {st}: 容量无效，丢弃")
            continue
        df["capacity_kw"] = float(cap)
        df["pv_id"] = st
        n_nan = int(df["power_kw"].isna().sum())
        if n_nan:
            print(f"[badong]  {st}: 仍有 {n_nan} 个功率缺失（跨天插值超限），将整行丢弃")
        df = df.dropna(subset=["power_kw"])
        frames.append(df)
        stats.append((st, float(df["power_kw"].max()), cap,
                      int(df["power_kw"].notna().sum()), n_nan))

    if not frames:
        print("[badong] 没有产出任何电站，请检查参数")
        return None

    frames = common_grid(frames)
    long = pd.concat(frames)
    # 全局按日覆盖率过滤（可选）
    if cfg["drop_days_below_coverage"] > 0:
        day_cov = long.groupby(long.index.date)["power_kw"].count() / len(frames)
        bad_days = set(day_cov[day_cov < cfg["drop_days_below_coverage"]].index)
        if bad_days:
            print(f"[badong] 丢弃覆盖率过低的日期：{sorted(map(str, bad_days))}")
            keep = [d not in bad_days for d in long.index.date]
            long = long[keep]
    long = long.reset_index().rename(columns={"index": "timestamp"})
    long = long[["timestamp", "pv_id", "power_kw", "irradiance", "capacity_kw"]]
    long.columns = ["timestamp", "pv_id", "power_kw", "irradiance_wm2", "capacity_kw"]
    out = os.path.join(out_dir, cfg.get("badong_out_name", "bacong_pv.csv"))
    long.to_csv(out, index=False)
    print(f"[badong] 输出 {out}：T={long['timestamp'].nunique()}  N={long['pv_id'].nunique()}  "
          f"行数={len(long):,}  容量范围={long['capacity_kw'].min():.1f}~{long['capacity_kw'].max():.1f} kW")
    for st, pmax, cap, npts, n_nan in stats:
        print(f"    {st}: max_power={pmax:.1f}kW  cap={cap:.1f}kW  点数={npts}  丢弃={n_nan}")
    return out


def station_capacity(df, st, cfg):
    """按配置计算站容量（kW）。"""
    mode = cfg["capacity_mode"]
    if mode == "auto":
        return float(df["power_kw"].max()) * 1.1 if df["power_kw"].notna().any() else None
    if mode == "fixed":
        return float(cfg["capacity_fixed_kw"])
    raise ValueError(f"unknown capacity_mode: {mode}")


# ---------------------------------------------------------------------------
# 南京
# ---------------------------------------------------------------------------
def build_nanjing(cfg, root, out_dir, stations_limit, out_name="nanjing_pv.csv"):
    if not os.path.isdir(root):
        print(f"[nanjing] 目录不存在，跳过：{root}")
        return None
    try:
        import xlrd
    except ImportError:
        print("[nanjing] 需要 xlrd：pip install xlrd")
        return None

    files = sorted(f for f in os.listdir(root) if f.lower().endswith(".xls"))
    print(f"[nanjing] 共 {len(files)} 个 xls 文件")
    if cfg["nanjing_stations"]:
        keep = {f for f in files
                if f.replace(".xls", "").replace("data_of_", "") in cfg["nanjing_stations"]}
        files = sorted(keep)
        print(f"[nanjing] 按站名筛选后 {len(files)} 个文件")
    if stations_limit:
        files = files[:stations_limit]

    start = pd.Timestamp(cfg["nanjing_start"])
    n_days, n_steps = 306, 96
    grid = pd.date_range(start, periods=n_days * n_steps, freq=f"{cfg['freq_min']}min")
    scale = 1.0 if cfg["nanjing_unit"] == "kW" else 1.0 / 1000.0

    frames = []
    for f in files:
        p = os.path.join(root, f)
        try:
            book = xlrd.open_workbook(p)
            sh = book.sheet_by_index(0)
        except Exception as e:
            print(f"[nanjing] 读取失败 {f}: {e}")
            continue
        if sh.nrows != n_days or sh.ncols != n_steps:
            print(f"[nanjing] {f}: 形状 {sh.nrows}x{sh.ncols} 与预期 {n_days}x{n_steps} 不符，跳过")
            continue
        mat = np.full((n_days, n_steps), np.nan)
        for r in range(n_days):
            for c in range(n_steps):
                v = sh.cell_value(r, c)
                if isinstance(v, (int, float)) and not (isinstance(v, float) and v != v):
                    mat[r, c] = v
        power = (mat.reshape(-1) * scale).astype(float)
        df = pd.DataFrame({"power_kw": power}, index=grid)
        # 论文口径的日内窗口截取（默认 08:15~18:00）
        if cfg["keep_window"]:
            tod = df.index.hour * 60 + df.index.minute
            df = df[(tod >= cfg["keep_window"][0]) & (tod <= cfg["keep_window"][1])]
        cs = clear_sky_irradiance(df.index, cfg["nanjing_lat"])
        night = cs <= cfg["irradiance_threshold_wm2"]
        df["power_kw"] = fill_series(df["power_kw"], cfg)
        if cfg["night_fill_zero"]:
            df.loc[night, "power_kw"] = df.loc[night, "power_kw"].fillna(0.0)
        df = fill_daily_gaps(df, "power_kw", cfg)
        df["irradiance"] = pd.Series(cs, index=df.index)
        if cfg["night_zero_force"]:
            df.loc[df["irradiance"] <= cfg["irradiance_threshold_wm2"], "power_kw"] = 0.0
        cap = station_capacity(df, f, cfg)
        if cap is None or cap <= 0:
            print(f"[nanjing] {f}: 容量无效，跳过")
            continue
        df["capacity_kw"] = float(cap)
        df["pv_id"] = f.replace(".xls", "")
        n_nan = int(df["power_kw"].isna().sum())
        if n_nan:
            print(f"[nanjing] {f}: {n_nan} 个功率缺失，将整行丢弃")
        df = df.dropna(subset=["power_kw"])
        frames.append(df)

    if not frames:
        print("[nanjing] 没有产出任何电站")
        return None
    frames = common_grid(frames)
    long = pd.concat(frames).reset_index().rename(columns={"index": "timestamp"})
    long = long[["timestamp", "pv_id", "power_kw", "irradiance", "capacity_kw"]]
    long.columns = ["timestamp", "pv_id", "power_kw", "irradiance_wm2", "capacity_kw"]
    out = os.path.join(out_dir, out_name)
    long.to_csv(out, index=False)
    print(f"[nanjing] 输出 {out}：T={long['timestamp'].nunique()}  N={long['pv_id'].nunique()}  "
          f"行数={len(long):,}  容量范围={long['capacity_kw'].min():.1f}~{long['capacity_kw'].max():.1f} kW")
    return out


def common_grid(frames):
    """对所有站保留的时间轴求交集，保证 pivot 成全站矩阵后无 NaN。"""
    common = set(frames[0].index)
    for df in frames[1:]:
        common &= set(df.index)
    common = pd.DatetimeIndex(sorted(common))
    print(f"[common] 站间共同时间轴：{len(common)} 个时刻"
          f"（{common[0]} ~ {common[-1]}）")
    return [df.reindex(common).dropna(subset=["power_kw"]) for df in frames]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="巴东/南京原始数据 → 统一长表 CSV")
    ap.add_argument("--badong-root", default=r"D:\glj\数据\巴东")
    ap.add_argument("--nanjing-root", default=r"D:\glj\数据\南京\各电站功率")
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--only", choices=["badong", "nanjing", "both"], default="both")
    ap.add_argument("--min-days", type=int, default=CONFIG["min_days_per_station"])
    ap.add_argument("--day-gap-limit", type=int, default=CONFIG["day_gap_limit_days"])
    ap.add_argument("--irr-fill", choices=["clear_sky", "era5", "real_only"],
                    default=CONFIG["irradiance_fill"])
    ap.add_argument("--badong-stations-limit", type=int, default=None, help="调试用：只处理前 N 个站")
    ap.add_argument("--nanjing-stations-limit", type=int, default=None, help="调试用：只处理前 N 个文件")
    ap.add_argument("--nanjing-stations", default=None,
                    help="逗号分隔的南京站名（DPV1,DPV2,...，不带 data_of_ 前缀），空=全部 38 站")
    ap.add_argument("--nanjing-out", default=None, help="南京输出 CSV 文件名（默认 nanjing_pv.csv）")
    ap.add_argument("--interp-method", choices=["linear", "pchip"],
                    default=CONFIG["interp_method"],
                    help="缺失插值方法：linear=线性（默认，历史口径）| pchip=保形三次")
    ap.add_argument("--badong-out", default=None, help="巴东输出 CSV 文件名（默认 bacong_pv.csv）")
    ap.add_argument("--stations-from", default=None,
                    help="从已有 CSV 读取 pv_id 白名单，锁定站集合（对照实验用）")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = dict(CONFIG)
    cfg["min_days_per_station"] = args.min_days
    cfg["day_gap_limit_days"] = args.day_gap_limit
    cfg["irradiance_fill"] = args.irr_fill
    cfg["interp_method"] = args.interp_method
    if args.badong_out:
        cfg["badong_out_name"] = args.badong_out
    if args.stations_from:
        wl = sorted(pd.read_csv(args.stations_from, usecols=["pv_id"])["pv_id"].astype(str).unique().tolist())
        cfg["station_whitelist"] = wl
        print(f"[badong] 站白名单来源 {args.stations_from}：{len(wl)} 个站")
    if args.nanjing_stations:
        cfg["nanjing_stations"] = [s.strip() for s in args.nanjing_stations.split(",")]

    print("=" * 60)
    print("转换配置：")
    for k in ("freq_min", "keep_window", "voltage_v", "cos_phi", "capacity_mode", "min_days_per_station",
              "day_gap_limit_days", "interp_method", "irradiance_fill", "night_zero_force",
              "badong_lat", "nanjing_lat", "nanjing_start", "nanjing_unit", "badong_out_name"):
        print(f"  {k} = {cfg[k]}")
    print("=" * 60)

    if args.only in ("badong", "both"):
        build_badong(cfg, args.badong_root, args.out_dir, args.min_days,
                     args.badong_stations_limit)
    if args.only in ("nanjing", "both"):
        build_nanjing(cfg, args.nanjing_root, args.out_dir, args.nanjing_stations_limit,
                      args.nanjing_out or "nanjing_pv.csv")
    print("完成。")


if __name__ == "__main__":
    main()

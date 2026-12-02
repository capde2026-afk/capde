# bridge.py
# ESP32가 보내는 센서 값을 노트북에서 받아서
#   1) CSV 파일로 저장하고
#   2) InfluxDB로 보내 Grafana에서 자세히 보이게 하고 (0.1초 간격)
#   3) ThingSpeak로 보내 홈페이지 안에서도 움직이게 하고 (16초 평균)
#   4) 흘수(거리센서 4개) + 자세(자이로)로 배수량을 계산해서
#      빈 배보다 늘어난 무게(착빙량 ice_g)를 구하는 '다리' 코드 (1초마다, 최근 5초 평균)
#
# ESP32가 보내는 한 줄: time_ms,d3,d4,d5,d6,roll,pitch
#   (거리 mm, 각도 °, 센서를 못 찾으면 -1)
#
# 처음 한 번:  py -m pip install pyserial requests numpy
# 실행:        py bridge.py
#   실행 중 명령 (글자 입력 후 Enter, 화면이 흘러가도 그냥 치면 됨)
#     z    : 빈 배 기준 잡기 (추를 모두 내리고 수면이 잔잔할 때)
#     150  : 실제 올린 추 무게[g] → 다음 5초 평균으로 계산값과 비교해 기록
#     q    : 종료
# 자이로 수평 보정 (한 번만):  py bridge.py --imu-zero
# 계산식 검증 (센서 없이):     py bridge.py --selftest
# 멈추기:      Ctrl + C  (또는 q)
#
# 이 파일에는 토큰(열쇠)이 들어가므로 GitHub에 올리지 마세요.

import csv
import json
import math
import os
import queue
import re
import struct
import sys
import threading
import time
from collections import deque
from datetime import datetime

import requests

try:
    import numpy as np
except ImportError:
    raise SystemExit("numpy가 없습니다:  py -m pip install numpy")

# ===== 설정 (여기만 고치면 됩니다) =====
SERIAL_PORT = "COM1"  # 블루투스 '송신' 포트. 비워두고 실행하면 연결할 수 있는 포트 목록을 보여줍니다
BAUD = 115200         # ESP32 코드의 Serial.begin(115200)과 같은 값

INFLUX_URL = "https://us-east-1-1.aws.cloud2.influxdata.com"  # 내 InfluxDB 주소
BUCKET = "icing"
TOKEN = "T2xvYqVmd4HA8umvpTUn4yThJTNIDfMvRGs9XBI19erqVNRcS5MM1fyhK8yLBAN9e4pl7KOPmnrKPt1wgqWO4Q=="   # 비워두면 InfluxDB 전송 없이 CSV만 저장합니다

# 홈페이지용 ThingSpeak (비워두면 ThingSpeak 전송은 건너뜁니다)
THINGSPEAK_WRITE_KEY = "1R5WPJV6L0048L0S"   # ThingSpeak 채널 → API Keys 탭 → Write API Key
TS_EVERY_SEC = 16     # 무료 계정은 15초에 한 번까지만 저장되므로 16초마다 평균값을 보냅니다
# ThingSpeak 필드 번호 약속 (홈페이지 index.html의 TS_FIELDS와 같아야 함, 최대 8개)
TS_FIELDS = {"d3": 1, "d4": 2, "d5": 3, "d6": 4, "roll": 5, "pitch": 6, "zone": 7, "ice_g": 8}
TS_URL = "https://api.thingspeak.com/update"

# ESP32가 보내는 값의 순서. ESP32 코드의 "time_ms,d3,d4,d5,d6,roll,pitch"와 같아야 합니다.
# (USB로 연결하면 ESP32가 처음에 보내는 제목 줄을 보고 자동으로 맞춥니다)
COLUMNS = ["time_ms", "d3", "d4", "d5", "d6", "roll", "pitch"]

SEND_EVERY_SEC = 1.0  # ESP32는 0.1초마다 값을 보내므로, 1초씩 모아서 한 번에 보냅니다
CSV_FOLDER = "csv"    # CSV를 저장할 폴더 (이 파일이 있는 곳에 만들어짐)

# ===== 착빙 무게 계산 설정 (STL 파일이 없으면 계산만 꺼지고 위 기능은 그대로 동작) =====
STL_PATH = "hull.stl"     # Rhino에서 내보낸 선체 외판 '닫힌 솔리드' STL (단위 mm, 이 파일과 같은 폴더)
BOW_AT_PLUS_X = None      # STL에서 선수가 길이축 +쪽이면 True, -쪽이면 False, None = 자동 판별
WATER_DENSITY = 0.998     # 수조 물 밀도 [g/cm^3]  (담수 20℃ ≈ 0.998)
EMPTY_MASS_G = None       # 저울로 잰 빈 배 질량[g] (예: 3250). 모르면 None — 착빙량 계산엔 없어도 됨

# 좌표 원점: 선체 길이 중앙(x=0), 중심선(y=0), 용골 바닥(z=0)
#   x: 선수 방향 +   y: 좌현 방향 +   z: 위 +      단위 mm
SENSOR_X_FORE = 60.0    # 선체중앙 → 선수쪽 센서까지 길이방향 거리
SENSOR_X_AFT = 55.0     # 선체중앙 → 선미쪽 센서까지 길이방향 거리
SENSOR_Z = 70.0         # 용골 바닥 → 센서 렌즈 높이 (실측 70 mm, 빈 배 기준(z)에서 보정되니 ±몇 mm는 괜찮음)
# 폭방향: 센서가 선체 외벽에 붙어 있으므로, STL에서 그 위치의 선체 반폭을 자동으로 구한 뒤
#         외벽 바깥면 → 센서 렌즈 중심 거리를 더함
LENS_FROM_WALL = 10.0   # 선체 외벽 바깥면 → 센서 렌즈 중심까지 [mm] ★ 실측
SENSOR_Y = None         # 중심선 → 렌즈 거리를 직접 재서 넣고 싶으면 숫자, None이면 위 방식으로 자동
# 거리센서 이름(COLUMNS의 이름) → (x, 현측, z).  ★ 실제로 어느 센서를 어디에 붙였는지에 맞게 고치세요 ★
SENSORS = {
    "d3": (+SENSOR_X_FORE, "좌", SENSOR_Z),   # 선수 좌현
    "d4": (+SENSOR_X_FORE, "우", SENSOR_Z),   # 선수 우현
    "d5": (-SENSOR_X_AFT, "좌", SENSOR_Z),    # 선미 좌현
    "d6": (-SENSOR_X_AFT, "우", SENSOR_Z),    # 선미 우현
}

# 자이로(MPU6050, 선체 중앙): X축 화살표를 선수 쪽으로 붙였다고 가정
#   roll = 횡경사(좌우 기울기), pitch = 트림(앞뒤 기울기)
USE_IMU = True
HEEL_SIGN = +1   # 좌현이 내려갈 때 roll이 +로 나오면 +1, -로 나오면 -1
TRIM_SIGN = +1   # 선수가 내려갈 때 pitch가 +로 나오면 +1, -로 나오면 -1
DRAFT_SIGMA_MM = 0.5     # 두 센서를 합칠 때 가중치: 거리센서 흘수 오차 추정 [mm]
IMU_SIGMA_DEG = 0.1      #                          자이로 각도 오차 추정 [deg]

WINDOW_SEC = 5.0          # 최근 몇 초 값을 평균 내서 계산할지
VALID_RANGE = (10, 400)   # 이 범위 밖 거리값은 버림 [mm] (-1, VL53L0X 오류값 8190 등 제거)
TARE_FILE = "tare.json"           # z로 잡은 빈 배 기준 (다음 실행 때 자동으로 불러옴)
IMU_ZERO_FILE = "imu_zero.json"   # --imu-zero 결과

NAMES = list(SENSORS)
SIDE = np.array([+1.0 if SENSORS[n][1] == "좌" else -1.0 for n in NAMES])   # 좌현 +, 우현 -
XYZ = np.array([[SENSORS[n][0], np.nan, SENSORS[n][2]] for n in NAMES])   # y는 선체를 읽은 뒤 채움


def set_sensor_positions(hull, verbose=True):
    """센서 y 위치 = 선체 반폭(STL, 그 x 위치·렌즈 높이 아래) + 외벽~렌즈 거리"""
    for i, n in enumerate(NAMES):
        y = SENSOR_Y if SENSOR_Y is not None else hull.half_breadth(XYZ[i, 0], XYZ[i, 2]) + LENS_FROM_WALL
        XYZ[i, 1] = SIDE[i] * y
    if verbose:
        print("  센서 위치[mm] (x 선수+, y 좌현+, z): "
              + "  ".join(f"{n}({x:+.0f}, {y:+.1f}, {z:.0f})" for n, (x, y, z) in zip(NAMES, XYZ)))


# ===== 한 줄 해석하기 =====
def parse_line(text, columns):
    """'1234,120,118,-1,130,0.12,-0.30' → {'time_ms': 1234.0, 'd3': 120.0, ...}
    숫자 줄이 아니거나 개수가 다르면 None"""
    parts = text.strip().split(",")
    if len(parts) != len(columns):
        return None
    try:
        values = [float(p) for p in parts]
    except ValueError:
        return None
    return dict(zip(columns, values))


def to_line_protocol(rec, ts_ms):
    """InfluxDB에 보낼 한 줄. 못 찾은 센서(-1)는 빼고 보냅니다."""
    fields = []
    for name, value in rec.items():
        if name == "time_ms":
            continue
        if name.startswith("d") and value < 0:
            continue
        fields.append(f"{name}={value:.3f}")
    if not fields:
        return None
    return f"icing,source=esp32 {','.join(fields)} {ts_ms}"


def send_to_influx(lines):
    r = requests.post(
        f"{INFLUX_URL.rstrip('/')}/api/v2/write",
        params={"bucket": BUCKET, "precision": "ms"},
        headers={"Authorization": f"Token {TOKEN}", "Content-Type": "text/plain; charset=utf-8"},
        data="\n".join(lines).encode("utf-8"),
        timeout=10,
    )
    if r.status_code == 204:
        return "InfluxDB 성공"
    if r.status_code == 401:
        return "InfluxDB 실패: 토큰이 틀렸거나 쓰기 권한이 없습니다"
    if r.status_code == 404:
        return "InfluxDB 실패: 버킷 이름이나 INFLUX_URL을 확인하세요"
    return f"InfluxDB 실패({r.status_code}): {r.text[:100]}"


class ThingSpeakSender:
    """값을 모아 두었다가 TS_EVERY_SEC마다 평균을 ThingSpeak로 보냄 (별도 스레드라 센서 읽기를 막지 않음)"""

    def __init__(self):
        self.sums, self.counts = {}, {}
        self.last_sent = time.time()
        self.result = ""          # 화면에 보여줄 마지막 전송 결과

    def add(self, rec):
        for name, v in rec.items():
            if name not in TS_FIELDS or (name.startswith("d") and v < 0):
                continue
            self.sums[name] = self.sums.get(name, 0.0) + v
            self.counts[name] = self.counts.get(name, 0) + 1

    def maybe_send(self):
        if time.time() - self.last_sent < TS_EVERY_SEC or not self.counts:
            return
        self.last_sent = time.time()
        params = {"api_key": THINGSPEAK_WRITE_KEY}
        for name, n in self.counts.items():
            params[f"field{TS_FIELDS[name]}"] = round(self.sums[name] / n, 2)
        self.sums, self.counts = {}, {}
        threading.Thread(target=self._send, args=(params,), daemon=True).start()

    def _send(self, params):
        try:
            r = requests.get(TS_URL, params=params, timeout=10)
            ok = r.status_code == 200 and r.text.strip() not in ("0", "-1", "")
            self.result = "ThingSpeak 성공" if ok else "ThingSpeak 실패: Write Key를 확인하세요"
        except requests.RequestException as e:
            self.result = f"ThingSpeak 실패: 인터넷 연결 확인 ({e.__class__.__name__})"


def show_ports(serial_module):
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    print("SERIAL_PORT가 비어 있습니다. 지금 연결할 수 있는 포트:")
    if not ports:
        print("  (없음) ESP32를 USB로 꽂았는지, 블루투스 페어링을 했는지 확인하세요.")
    for p in ports:
        print(f"  {p.device:8s} {p.description}")
    print('위에서 ESP32 포트를 골라 SERIAL_PORT = "COM5" 처럼 적고 다시 실행하세요.')
    print("  USB 연결: 이름에 CP210x, CH340, USB-SERIAL 이 들어간 포트")
    print("  블루투스: '블루투스 링크를 통한 표준 직렬' 포트 (발신 포트, 가이드 참고)")


def short(rec):
    parts = []
    for name, v in rec.items():
        if name == "time_ms":
            continue
        if name.startswith("d"):
            parts.append(f"{name}={'-' if v < 0 else int(v)}")
        else:
            parts.append(f"{name}={v:.2f}")
    return " ".join(parts)


# ===== 착빙 무게 계산 ① 선체 STL =====
def load_stl(path):
    """STL(바이너리/ASCII) → 삼각형 배열 (N, 3꼭짓점, xyz)"""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):  # 바이너리 STL
            rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            return np.frombuffer(data, dtype=rec, count=n, offset=84)["v"].astype(float)
    nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)  # ASCII STL
    return np.array(nums, dtype=float).reshape(-1, 3, 3)


class Hull:
    def __init__(self, tris, bow_at_plus_x=BOW_AT_PLUS_X, verbose=True):
        t = np.array(tris, dtype=float)

        # 단위: 전체 크기가 5 미만이면 m 단위로 보고 mm로 변환
        if np.ptp(t.reshape(-1, 3), axis=0).max() < 5:
            t *= 1000.0
        # 길이 방향이 Y축으로 되어 있으면 90° 회전해서 X축으로
        ext = np.ptp(t.reshape(-1, 3), axis=0)
        axis = "X"
        if ext[1] > ext[0]:
            t = np.stack([t[..., 1], -t[..., 0], t[..., 2]], axis=-1)
            axis = "Y"
        # 원점 맞추기: 길이 중앙, 중심선, 용골 바닥
        v = t.reshape(-1, 3)
        lo, hi = v.min(0), v.max(0)
        t -= np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])

        # 선수 방향: 끝단 폭이 좁은 쪽 = 선수 (트랜섬 선미는 넓음)
        L = hi[0] - lo[0]
        v = t.reshape(-1, 3)
        w_plus = np.abs(v[v[:, 0] > L / 2 - 0.03 * L, 1]).max()
        w_minus = np.abs(v[v[:, 0] < -L / 2 + 0.03 * L, 1]).max()
        bow_plus = (w_plus <= w_minus) if bow_at_plus_x is None else bow_at_plus_x
        if not bow_plus:  # 선수가 -쪽이면 180° 회전
            t[..., 0] *= -1
            t[..., 1] *= -1

        self.tris = t
        self.L, self.B, self.D = np.ptp(t.reshape(-1, 3), axis=0)
        self.closed = self._is_closed()
        if verbose:
            how = "자동 판별" if bow_at_plus_x is None else "설정값"
            print(f"착빙 무게 계산: 켜짐 | 선체 L {self.L:.1f}  B {self.B:.1f}  D {self.D:.1f} mm"
                  f" | 선수: STL의 {'+' if bow_plus else '-'}{axis}쪽 ({how})")
            if not self.closed:
                print("  ⚠ STL이 닫혀 있지 않습니다. Rhino에서 Cap 등으로 닫힌 솔리드로 만든 뒤 다시 내보내세요.")

    def _is_closed(self):
        """모든 모서리가 정확히 두 삼각형에 공유되면 닫힌 솔리드"""
        v = np.round(self.tris.reshape(-1, 3), 3) + 0.0
        _, idx = np.unique(v, axis=0, return_inverse=True)
        f = idx.reshape(-1, 3)
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        _, cnt = np.unique(e, axis=0, return_counts=True)
        return bool(np.all(cnt == 2))

    def submerged(self, T0, a=0.0, b=0.0):
        """수면 z = T0 + a·x + b·y 아래 잠긴 부피[mm³]와 부심 위치(x, y, z)

        STL 삼각형을 수면으로 잘라 물속 부분만 남기고, 수면 위의 한 점을 꼭짓점으로 하는
        사면체 부피를 모두 더한다(발산정리). 꼭짓점이 수면 위에 있으니 수면 단면(뚜껑)의
        기여는 0이 되어 따로 막을 필요가 없다.
        """
        P = np.array([0.0, 0.0, T0])
        v = self.tris - P
        s = v[..., 2] - a * v[..., 0] - b * v[..., 1]   # 수면 기준 높이 (- 이면 물속)
        below = s < 0
        nb = below.sum(axis=1)

        def roll(vv, ss, k):  # 꼭짓점 순서를 회전(면 방향 유지)해서 k번째를 맨 앞으로
            i = (np.arange(3)[None, :] + k[:, None]) % 3
            return np.take_along_axis(vv, i[:, :, None], 1), np.take_along_axis(ss, i, 1)

        def cut(p0, p1, s0, s1):  # 모서리와 수면의 교점
            return p0 + (s0 / (s0 - s1))[:, None] * (p1 - p0)

        parts = [v[nb == 3]]                              # 전부 물속
        m = nb == 1                                       # 한 꼭짓점만 물속 → 삼각형 1개
        if m.any():
            vv, ss = roll(v[m], s[m], np.argmax(below[m], axis=1))
            p01 = cut(vv[:, 0], vv[:, 1], ss[:, 0], ss[:, 1])
            p02 = cut(vv[:, 0], vv[:, 2], ss[:, 0], ss[:, 2])
            parts.append(np.stack([vv[:, 0], p01, p02], 1))
        m = nb == 2                                       # 두 꼭짓점 물속 → 사각형(삼각형 2개)
        if m.any():
            vv, ss = roll(v[m], s[m], np.argmin(below[m], axis=1))
            p01 = cut(vv[:, 0], vv[:, 1], ss[:, 0], ss[:, 1])
            p02 = cut(vv[:, 0], vv[:, 2], ss[:, 0], ss[:, 2])
            parts.append(np.stack([p01, vv[:, 1], vv[:, 2]], 1))
            parts.append(np.stack([p01, vv[:, 2], p02], 1))

        T = np.concatenate(parts)
        if len(T) == 0:
            return 0.0, P
        dV = np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])) / 6.0
        V = dV.sum()
        if V == 0:
            return 0.0, P
        Bc = (dV[:, None] * T.sum(axis=1)).sum(0) / (4.0 * V) + P
        return abs(V), Bc

    def displacement_g(self, T0, a=0.0, b=0.0):
        V, _ = self.submerged(T0, a, b)
        return V * WATER_DENSITY / 1000.0   # mm³ × g/cm³ → g

    def half_breadth(self, x0, z_max=None):
        """길이 x0 위치에서 선체 단면의 반폭[mm] (z_max 아래 부분 중 가장 넓은 곳)"""
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            p, q = self.tris[:, i], self.tris[:, j]
            m = ((p[:, 0] - x0) * (q[:, 0] - x0) <= 0) & (p[:, 0] != q[:, 0])
            t = (x0 - p[m, 0]) / (q[m, 0] - p[m, 0])
            pts.append(p[m] + t[:, None] * (q[m] - p[m]))
        pts = np.concatenate(pts)
        if len(pts) == 0:
            raise RuntimeError(f"x = {x0:+.0f} mm 위치가 선체 밖입니다. SENSOR_X 값을 확인하세요.")
        if z_max is not None and np.any(pts[:, 2] <= z_max):
            pts = pts[pts[:, 2] <= z_max]
        return float(np.abs(pts[:, 1]).max())


# ===== 착빙 무게 계산 ② 수면 맞추기 =====
def load_imu_zero():
    if os.path.exists(IMU_ZERO_FILE):
        with open(IMU_ZERO_FILE, encoding="utf-8") as f:
            z = json.load(f)
        return [z["roll"], z["pitch"]]
    return None


def imu_slopes(imu, zero=None):
    """자이로 roll·pitch[deg] → 수면 기울기 (a: 트림, b: 횡경사)  —  +a 선수↓, +b 좌현↓"""
    z = zero or (0.0, 0.0)
    heel = HEEL_SIGN * (imu[0] - z[0])
    trim = TRIM_SIGN * (imu[1] - z[1])
    return math.tan(math.radians(trim)), math.tan(math.radians(heel))


def fit_plane(draft, slopes=None):
    """흘수(일부 nan 가능) + 자이로 기울기 → 수면 z = T0 + a·x + b·y  (가중 최소제곱)"""
    ok = np.isfinite(draft)
    if ok.sum() < 1 or (slopes is None and ok.sum() < 3):
        raise RuntimeError(f"수면을 정할 데이터 부족 (유효 거리센서 {ok.sum()}개, 자이로 {'O' if slopes else 'X'})")
    rows = [np.array([1.0, x, y]) / DRAFT_SIGMA_MM for x, y, _ in XYZ[ok]]
    rhs = list(draft[ok] / DRAFT_SIGMA_MM)
    if slopes is not None:
        s = math.tan(math.radians(IMU_SIGMA_DEG))
        rows += [np.array([0.0, 1.0, 0.0]) / s, np.array([0.0, 0.0, 1.0]) / s]
        rhs += [slopes[0] / s, slopes[1] / s]
    p, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    resid = np.where(ok, draft - (p[0] + p[1] * XYZ[:, 0] + p[2] * XYZ[:, 1]), np.nan)
    return tuple(p), resid


def analyze(hull, dist, imu=None, zero=None, corr=None):
    """거리[mm] (SENSORS 순서, 못 읽은 센서 nan) + 자이로 (roll, pitch)[deg] → 흘수·트림·횡경사·배수량

    corr: 빈 배 기준(tare)에서 구한 센서별 높이 보정값[mm]
    """
    dist = np.asarray(dist, dtype=float)
    draft_raw = XYZ[:, 2] - dist                     # 흘수 = 센서 높이 - 수면까지 거리
    draft = draft_raw + (0.0 if corr is None else corr)
    sl_imu = imu_slopes(imu, zero) if (USE_IMU and imu is not None) else None

    (T0, a, b), resid = fit_plane(draft, sl_imu)
    V, Bc = hull.submerged(T0, a, b)
    deg = lambda s: math.degrees(math.atan(s))

    r = {
        "dist": dist, "draft_raw": draft_raw, "draft": draft, "imu": imu,
        "plane": (T0, a, b), "T_mid": T0,
        "trim_deg": deg(a),          # + : 선수가 더 잠김
        "heel_deg": deg(b),          # + : 좌현이 더 잠김
        "resid_mm": float(np.nanmax(np.abs(resid))),
        "disp_g": V * WATER_DENSITY / 1000.0,
        "LCB": Bc[0], "TCB": Bc[1], "VCB": Bc[2],
        "trim_dist": None, "heel_dist": None, "trim_imu": None, "heel_imu": None,
    }
    if np.isfinite(draft).sum() >= 3:           # 비교용: 거리센서만으로 구한 기울기
        (_, ad, bd), _ = fit_plane(draft)
        r["trim_dist"], r["heel_dist"] = deg(ad), deg(bd)
    if sl_imu is not None:                      # 비교용: 자이로만으로 구한 기울기
        r["trim_imu"], r["heel_imu"] = deg(sl_imu[0]), deg(sl_imu[1])
    return r


def tare(hull, dist, imu=None, zero=None, empty_mass=None):
    """빈 배 측정 → 센서별 높이 보정값

    빈 배의 수면을 (자이로 기울기 + 거리센서 평균)으로 정한 뒤, 네 센서가 그 수면에
    정확히 맞도록 센서별 보정값을 만든다. 센서 높이를 1 mm 단위로 정확히 재기 어려운
    오차가 여기서 없어진다. 저울 질량을 주면 중앙흘수까지 그 질량에 맞춘다.
    """
    r = analyze(hull, dist, imu, zero)
    if USE_IMU and imu is not None:
        # 기울기는 자이로 값 그대로, 중앙흘수는 거리센서 평균 → 이후 두 센서가 서로 어긋나지 않음
        a, b = imu_slopes(imu, zero)
        ok = np.isfinite(r["draft_raw"])
        T0 = float(np.mean(r["draft_raw"][ok] - a * XYZ[ok, 0] - b * XYZ[ok, 1]))
    else:
        T0, a, b = r["plane"]
    if empty_mass:
        lo, hi = T0 - 40, T0 + 40
        if hull.displacement_g(lo, a, b) > empty_mass or hull.displacement_g(hi, a, b) < empty_mass:
            raise RuntimeError("±40 mm 범위에서 빈 배 질량과 안 맞습니다. SENSOR_Z·STL 단위를 확인하세요.")
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if hull.displacement_g(mid, a, b) < empty_mass else (lo, mid)
        T0 = (lo + hi) / 2
    corr = (T0 + a * XYZ[:, 0] + b * XYZ[:, 1]) - r["draft_raw"]   # 죽은 센서는 nan 유지
    return corr, analyze(hull, dist, imu, zero, corr)


def grams_per_mm(hull, r):
    """현재 자세에서 흘수 1 mm 변화당 배수량 변화 [g/mm]"""
    T0, a, b = r["plane"]
    return hull.displacement_g(T0 + 0.5, a, b) - hull.displacement_g(T0 - 0.5, a, b)


def robust_mean(col, floor):
    """튀는 값은 버리고 평균 (센서가 1 mm 단위라 평균을 내야 1 mm보다 촘촘해짐)"""
    m = np.median(col)
    mad = 1.4826 * np.median(np.abs(col - m))
    return float(col[np.abs(col - m) <= max(3 * mad, floor)].mean())


# ===== 착빙 무게 계산 ③ 실시간 계산기 =====
class IceCalculator:
    """ESP32 값을 계속 모아 두었다가 1초마다 최근 WINDOW_SEC초 평균으로 배수량·착빙량 계산"""

    def __init__(self, stamp):
        self.on = False
        self.ice = None
        if not os.path.exists(STL_PATH):
            print(f"착빙 무게 계산: 꺼짐 ({STL_PATH} 없음 — Rhino에서 닫힌 솔리드 STL로 내보내 이 폴더에 두세요)")
            return
        self.hull = Hull(load_stl(STL_PATH))
        set_sensor_positions(self.hull)
        self.on = True
        self.samples = deque()           # (pc시각, [거리 4개], roll, pitch)
        self.zero = load_imu_zero() if USE_IMU else None
        if USE_IMU and self.zero is None:
            print("  (자이로 수평 보정 파일 없음 — 착빙량 계산은 괜찮고, 트림·횡경사 절댓값에만 작은 오차)")
        self.ref = self._load_tare()     # 빈 배 기준
        self.pending = None              # 진행 중인 z / 검증 측정
        self.result, self.error = None, "값 모으는 중"
        self.warned = {}
        self.missing_warned = False

        path = os.path.join(CSV_FOLDER, f"calc_{stamp}.csv")
        self.fp = open(path, "w", newline="", encoding="utf-8-sig")
        self.w = csv.writer(self.fp)
        self.w.writerow(["pc_time", "상태", "실제추g"] + [f"dist_{n}" for n in NAMES] + ["roll", "pitch"]
                        + [f"흘수_{n}" for n in NAMES]
                        + ["중앙흘수", "트림deg", "횡경사deg", "트림_거리", "횡경사_거리", "트림_자이로", "횡경사_자이로",
                           "배수량g", "착빙g", "오차g"])
        print(f"계산 결과 CSV: {os.path.abspath(path)}")

    # --- 값 모으기 ---
    def add(self, rec):
        if not all(n in rec for n in NAMES):
            if not self.missing_warned:
                print(f"⚠ ESP32 값에 {NAMES} 중 없는 이름이 있습니다. 설정의 SENSORS 이름을 COLUMNS와 맞추세요.")
                self.missing_warned = True
            return
        now = time.time()
        d = [rec[n] for n in NAMES]
        self.samples.append((now, d, rec.get("roll", math.nan), rec.get("pitch", math.nan)))
        while self.samples and self.samples[0][0] < now - 60:     # 1분 넘은 값은 버림
            self.samples.popleft()

    def means(self, t_from):
        """t_from 이후 값들의 센서별 평균 → 거리(못 읽은 센서 nan), 자이로(roll, pitch) 또는 None"""
        rows = [s for s in self.samples if s[0] >= t_from]
        if not rows:
            raise RuntimeError("최근 값 없음")
        dist = np.full(len(NAMES), np.nan)
        arr = np.array([r[1] for r in rows], dtype=float)
        for i in range(len(NAMES)):
            col = arr[:, i]
            col = col[(col >= VALID_RANGE[0]) & (col <= VALID_RANGE[1])]
            if len(col) >= 5:
                dist[i] = robust_mean(col, 2.0)
        imu = None
        ang = np.array([[r[2], r[3]] for r in rows], dtype=float)
        ang = ang[np.all(np.isfinite(ang), axis=1)]
        if USE_IMU and len(ang) >= 5:
            imu = [robust_mean(ang[:, 0], 0.5), robust_mean(ang[:, 1], 0.5)]
        return dist, imu, len(rows)

    # --- 키보드 명령 ---
    def request(self, kind, true_w=None):
        if kind == "check" and not self.ref:
            print("\n먼저 빈 배 상태에서 z 로 기준을 잡으세요.")
            return
        now = time.time()
        self.pending = {"kind": kind, "start": now, "until": now + WINDOW_SEC, "true_w": true_w}
        what = "빈 배 기준" if kind == "tare" else f"검증(실제 {true_w:g} g)"
        print(f"\n[{what}] 지금부터 {WINDOW_SEC:.0f}초 동안 측정합니다. 배를 건드리지 마세요.")

    def _finish_pending(self):
        p, self.pending = self.pending, None
        try:
            dist, imu, n = self.means(p["start"])
            if p["kind"] == "tare":
                corr, r0 = tare(self.hull, dist, imu, self.zero, EMPTY_MASS_G)
                self.ref = {
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "corr": corr, "disp0_g": r0["disp_g"], "zero": self.zero,
                    "xyz": np.round(XYZ, 1).tolist(),
                    "trim_dist": r0["trim_dist"], "heel_dist": r0["heel_dist"],
                    "trim_imu": r0["trim_imu"], "heel_imu": r0["heel_imu"],
                }
                self._save_tare()
                txt = "  ".join(f"{k} {'--' if not np.isfinite(c) else f'{c:+.2f}'}" for k, c in zip(NAMES, corr))
                print(f"\n[빈 배 기준 저장] ({n}줄) 센서별 높이 보정 {txt} mm | 배수량 {r0['disp_g']:.1f} g"
                      f" | 감도: 흘수 1 mm ≈ {grams_per_mm(self.hull, r0):.0f} g")
                if np.nanmax(np.abs(corr)) > 5:
                    print("  ⚠ 보정값이 5 mm 넘음 → SENSOR_Z·센서 위치 값이나 센서 장착을 확인하세요")
                self._log("빈배기준", r0, 0.0)
            else:
                r = analyze(self.hull, dist, imu, self.zero, self.ref["corr"])
                ice = r["disp_g"] - self.ref["disp0_g"]
                tw = p["true_w"]
                err = ice - tw
                pct = f" = {100 * err / tw:+.1f}%" if tw else ""
                print(f"\n[검증] 계산 {ice:.1f} g / 실제 {tw:g} g → 오차 {err:+.1f} g{pct}"
                      f"  (트림 {r['trim_deg']:+.2f}°, 횡경사 {r['heel_deg']:+.2f}°)")
                self._log("검증", r, ice, tw)
        except RuntimeError as e:
            print("\n[측정 실패]", e)

    # --- 1초마다 호출 ---
    def update(self, ts_ms):
        """최근 WINDOW_SEC초 평균으로 계산 → InfluxDB에 보낼 한 줄 (계산 못 하면 None)"""
        if self.pending and time.time() >= self.pending["until"]:
            self._finish_pending()
        try:
            dist, imu, _ = self.means(time.time() - WINDOW_SEC)
            r = analyze(self.hull, dist, imu, self.zero, self.ref["corr"] if self.ref else None)
        except RuntimeError as e:
            self.result, self.ice, self.error = None, None, str(e)
            return None
        self.result = r
        self.ice = float(r["disp_g"] - self.ref["disp0_g"]) if self.ref else None
        self._sign_check(r)
        self._log("실시간", r, self.ice)
        fields = {"disp_g": r["disp_g"], "draft_mid": r["T_mid"], "trim_deg": r["trim_deg"], "heel_deg": r["heel_deg"]}
        if self.ice is not None:
            fields["ice_g"] = self.ice
        return "icing,source=calc " + ",".join(f"{k}={v:.3f}" for k, v in fields.items()) + f" {ts_ms}"

    def status(self):
        s = ""
        if self.pending:
            left = max(0.0, self.pending["until"] - time.time())
            s = f"[{'빈 배 기준' if self.pending['kind'] == 'tare' else '검증'} 측정 중 {left:.0f}초] "
        r = self.result
        if r is None:
            return s + f"계산 대기 ({self.error})"
        s += f"흘수 {r['T_mid']:.1f}mm 트림 {r['trim_deg']:+.2f}° 횡경사 {r['heel_deg']:+.2f}° 배수량 {r['disp_g']:.0f}g"
        return s + (f" 착빙 {self.ice:+.1f}g" if self.ice is not None else "  (빈 배 기준 없음: z 입력)")

    def _sign_check(self, r):
        """빈 배 기준 대비 기울기 변화가 거리센서와 자이로에서 반대면 → 센서 배치나 부호 설정이 틀린 것"""
        if not self.ref:
            return
        for key, name, var in (("trim", "트림", "TRIM_SIGN"), ("heel", "횡경사", "HEEL_SIGN")):
            vals = (self.ref[f"{key}_dist"], self.ref[f"{key}_imu"], r[f"{key}_dist"], r[f"{key}_imu"])
            if None in vals:
                continue
            dd, di = vals[2] - vals[0], vals[3] - vals[1]
            if abs(dd) > 0.3 and abs(di) > 0.3 and dd * di < 0 and time.time() - self.warned.get(key, 0) > 30:
                self.warned[key] = time.time()
                print(f"\n⚠ {name} 변화가 거리센서({dd:+.2f}°)와 자이로({di:+.2f}°)에서 반대"
                      f" → SENSORS 위치(어느 d가 어디인지)나 {var} 부호를 확인하세요")

    # --- 파일 ---
    def _log(self, tag, r, ice=None, true_w=None):
        rd = lambda v, k=2: None if (v is None or not np.isfinite(v)) else round(float(v), k)
        imu = r["imu"] if r["imu"] is not None else [None, None]
        err = None if (ice is None or true_w is None) else ice - true_w
        self.w.writerow([datetime.now().isoformat(timespec="milliseconds"), tag, true_w]
                        + [rd(v) for v in r["dist"]] + [rd(v, 3) for v in imu] + [rd(v) for v in r["draft"]]
                        + [rd(r["T_mid"]), rd(r["trim_deg"], 3), rd(r["heel_deg"], 3),
                           rd(r["trim_dist"], 3), rd(r["heel_dist"], 3), rd(r["trim_imu"], 3), rd(r["heel_imu"], 3),
                           rd(r["disp_g"], 1), rd(ice, 1), rd(err, 1)])
        self.fp.flush()

    def _save_tare(self):
        ref = dict(self.ref)
        ref["corr"] = {n: (None if not np.isfinite(c) else float(c)) for n, c in zip(NAMES, self.ref["corr"])}
        with open(TARE_FILE, "w", encoding="utf-8") as f:
            json.dump(ref, f, ensure_ascii=False, indent=1)

    def _load_tare(self):
        if not os.path.exists(TARE_FILE):
            print("빈 배 기준 없음 → 추를 모두 내린 상태에서 z 입력")
            return None
        with open(TARE_FILE, encoding="utf-8") as f:
            ref = json.load(f)
        if (set(ref.get("corr", {})) != set(NAMES) or ref.get("zero") != self.zero
                or ref.get("xyz") != np.round(XYZ, 1).tolist()):
            print("저장된 빈 배 기준이 지금 설정(센서 이름·위치·자이로 보정)과 달라 쓰지 않습니다 → z 로 다시 잡으세요")
            return None
        ref["corr"] = np.array([np.nan if ref["corr"][n] is None else ref["corr"][n] for n in NAMES])
        print(f"빈 배 기준 불러옴 ({ref['time']}) — 배 상태가 바뀌었으면 z 로 다시 잡으세요")
        return ref

    def close(self):
        if self.on:
            self.fp.close()


# ===== 키보드 명령 (센서 읽기를 막지 않도록 따로 돌림) =====
def read_keyboard(q):
    while True:
        try:
            q.put(input().strip())
        except (EOFError, KeyboardInterrupt):
            return


def handle_command(cmd, calc):
    if not cmd:
        return
    if cmd.lower() == "q":
        raise KeyboardInterrupt
    if not calc.on:
        print("\n착빙 무게 계산이 꺼져 있습니다 (STL 파일 없음).")
        return
    if cmd.lower() == "z":
        calc.request("tare")
        return
    try:
        calc.request("check", float(cmd))
    except ValueError:
        print("\n명령: z = 빈 배 기준 잡기 | 숫자(예: 150) = 실제 추 무게와 비교 | q = 종료")


# ===== 자이로 수평 보정 (py bridge.py --imu-zero) =====
def read_for(ser, columns, seconds):
    """seconds 동안 들어온 값 줄 모으기"""
    recs, t_end = [], time.time() + seconds
    ser.reset_input_buffer()
    while time.time() < t_end:
        text = ser.readline().decode("utf-8", errors="ignore").strip()
        if text.startswith("time_ms"):
            columns[:] = text.split(",")
            continue
        rec = parse_line(text, columns)
        if rec:
            recs.append(rec)
    return recs


def run_imu_zero():
    """책상 위 수평 보정: 두 방향으로 놓고 평균 → 자이로 장착 기울기만 남고 책상 기울기는 상쇄"""
    import serial

    def measure():
        recs = read_for(ser, columns, WINDOW_SEC)
        ang = np.array([[r["roll"], r["pitch"]] for r in recs if "roll" in r and "pitch" in r])
        if len(ang) < 5:
            raise SystemExit("roll, pitch 값이 안 들어옵니다. ESP32 출력과 COLUMNS를 확인하세요.")
        return np.array([robust_mean(ang[:, 0], 0.5), robust_mean(ang[:, 1], 0.5)])

    columns = list(COLUMNS)
    with serial.Serial(SERIAL_PORT, BAUD, timeout=1) as ser:
        input("\n[수평 보정 1/2] 배를 평평한 책상에 바닥이 고르게 닿도록 놓고 Enter ▶ ")
        m1 = measure()
        s = input("[수평 보정 2/2] 배를 같은 자리에서 180° 돌려 놓고 Enter (건너뛰려면 s) ▶ ").strip()
        if s.lower() == "s":
            zero = m1
        else:
            m2 = measure()
            zero = (m1 + m2) / 2
            tilt = (m1 - m2) / 2
            print(f"  책상 기울기 roll {tilt[0]:+.2f}°, pitch {tilt[1]:+.2f}° (보정에서 제외됨)")
    with open(IMU_ZERO_FILE, "w", encoding="utf-8") as f:
        json.dump({"roll": float(zero[0]), "pitch": float(zero[1])}, f)
    print(f"  자이로 장착 기울기 roll {zero[0]:+.2f}°, pitch {zero[1]:+.2f}° → {IMU_ZERO_FILE} 저장")
    if os.path.exists(TARE_FILE):
        print("  수평 보정이 바뀌었으니 다음 실행 때 빈 배 기준(z)을 다시 잡으세요.")


# ===== 실행 =====
def main():
    # VS Code 실행 버튼 등 어디서 실행해도 hull.stl·csv 폴더·tare.json을 이 파일이 있는 폴더 기준으로 찾도록
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if "--selftest" in sys.argv:
        return selftest()

    import serial

    if not SERIAL_PORT:
        show_ports(serial)
        return
    if "--imu-zero" in sys.argv:
        return run_imu_zero()

    use_influx = bool(TOKEN) and not TOKEN.startswith("여기에")
    if not use_influx:
        print("TOKEN이 없어 InfluxDB 전송은 건너뛰고 CSV만 저장합니다.")
    ts = ThingSpeakSender() if THINGSPEAK_WRITE_KEY and not THINGSPEAK_WRITE_KEY.startswith("여기에") else None
    print("홈페이지(ThingSpeak) 전송:", f"켜짐, {TS_EVERY_SEC}초마다 평균값" if ts else "꺼짐 (THINGSPEAK_WRITE_KEY 없음)")

    columns = list(COLUMNS)
    os.makedirs(CSV_FOLDER, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(CSV_FOLDER, f"data_{stamp}.csv")
    f = open(csv_path, "w", newline="", encoding="utf-8-sig")   # 엑셀에서 한글 안 깨지게
    writer = csv.writer(f)
    writer.writerow(["pc_time"] + columns)
    print(f"CSV 저장 위치: {os.path.abspath(csv_path)}")

    calc = IceCalculator(stamp)
    commands = queue.Queue()
    threading.Thread(target=read_keyboard, args=(commands,), daemon=True).start()
    if calc.on:
        print("명령: z = 빈 배 기준 잡기 | 숫자(예: 150) = 실제 추 무게와 비교 | q = 종료  (입력 후 Enter)")

    buffer, received, last_rec = [], 0, None
    last_report = time.time()
    mismatch = 0

    try:
        while True:
            try:
                with serial.Serial(SERIAL_PORT, BAUD, timeout=1) as ser:
                    print(f"{SERIAL_PORT} 연결됨. ESP32 값을 기다리는 중...")
                    while True:
                        while not commands.empty():
                            handle_command(commands.get(), calc)

                        text = ser.readline().decode("utf-8", errors="ignore").strip()
                        if text:
                            if text.startswith("time_ms"):           # ESP32의 제목 줄 → 순서 자동 맞춤
                                new_columns = text.split(",")
                                if new_columns != columns:
                                    columns = new_columns
                                    writer.writerow(["pc_time"] + columns)
                                print("값 순서:", text)
                                continue
                            rec = parse_line(text, columns)
                            if rec is None:
                                if text[0].isdigit() and text.count(","):
                                    mismatch += 1                      # 연결 직후 잘린 줄 하나는 무시
                                    if mismatch == 5:
                                        print("값 개수가 COLUMNS와 다릅니다. ESP32 코드의 출력 순서에 맞게 COLUMNS를 고치세요:", text)
                                elif not text[0].isdigit():
                                    print("ESP32:", text)              # 'Sensor 3 OK' 같은 안내 문구
                                continue
                            mismatch = 0
                            now = datetime.now()
                            writer.writerow([now.isoformat(timespec="milliseconds")] + text.split(","))
                            line = to_line_protocol(rec, int(now.timestamp() * 1000))
                            if line:
                                buffer.append(line)
                            received += 1
                            last_rec = rec
                            if ts:
                                ts.add(rec)
                            if calc.on:
                                calc.add(rec)

                        if time.time() - last_report >= SEND_EVERY_SEC:
                            last_report = time.time()
                            f.flush()
                            if received == 0:
                                print(time.strftime("%H:%M:%S"), "받은 값 없음 (ESP32 전원과 연결을 확인하세요)")
                                continue
                            calc_text = ""
                            if calc.on:                                 # 착빙 무게 계산 (1초마다)
                                line = calc.update(int(time.time() * 1000))
                                if line:
                                    buffer.append(line)
                                if ts and calc.ice is not None:
                                    ts.add({"ice_g": calc.ice})
                                calc_text = " | " + calc.status()
                            result = "CSV만 저장"
                            if use_influx and buffer:
                                try:
                                    result = send_to_influx(buffer)
                                    if "성공" in result:
                                        buffer.clear()
                                except requests.RequestException as e:
                                    result = f"InfluxDB 실패: 인터넷 연결 확인 ({e.__class__.__name__})"
                                if len(buffer) > 3000:          # 계속 실패하면 오래된 값부터 버림
                                    del buffer[:-3000]
                            elif not use_influx:
                                buffer.clear()
                            if ts:
                                ts.maybe_send()
                                if ts.result:                   # 새 ThingSpeak 결과가 있으면 같이 표시
                                    result += f", {ts.result}"
                                    ts.result = ""
                            print(time.strftime("%H:%M:%S"), f"{received}줄 받음", result, "|", short(last_rec) + calc_text)
                            received = 0
            except serial.SerialException as e:
                print(f"{SERIAL_PORT} 연결 실패: {e}")
                print("  포트 번호가 맞는지, 아두이노 시리얼 모니터가 켜져 있지 않은지 확인하세요. 3초 뒤 다시 시도합니다.")
                time.sleep(3)
    except KeyboardInterrupt:
        if use_influx and buffer:                       # 남은 값 마저 보내기
            try:
                print("남은 값 전송:", send_to_influx(buffer))
            except requests.RequestException:
                pass
        print("\n멈췄습니다. CSV 저장 위치:", os.path.abspath(csv_path))
    finally:
        f.close()
        calc.close()


# ===== 계산식 검증 (py bridge.py --selftest) =====
def _orient_outward(tris, inside):
    """볼록한 시험용 형상의 면 방향을 바깥쪽으로 통일"""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    flip = np.einsum("ij,ij->i", n, tris.mean(1) - inside) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris


def _box(L, B, H):
    c = np.array([[x, y, z] for x in (-L / 2, L / 2) for y in (-B / 2, B / 2) for z in (0, H)])
    q = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    t = np.array([[c[a], c[b], c[d]] for a, b, cc, d in q] + [[c[b], c[cc], c[d]] for a, b, cc, d in q])
    return _orient_outward(t, np.array([0, 0, H / 2]))


def _wigley(L, B, H, nx=200, nz=60):
    """위그리 선형: y = B/2·(1-(2x/L)²)·(1-((H-z)/H)²), 갑판(z=H)으로 막은 닫힌 솔리드"""
    xs, zs = np.linspace(-L / 2, L / 2, nx + 1), np.linspace(0, H, nz + 1)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    Y = B / 2 * (1 - (2 * X / L) ** 2) * (1 - ((H - Z) / H) ** 2)
    out = []
    for sg in (1, -1):
        P = np.stack([X, sg * Y, Z], -1)
        a, b, c, d = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
        out += [np.stack([a, b, c], -2).reshape(-1, 3, 3), np.stack([a, c, d], -2).reshape(-1, 3, 3)]
    yd = B / 2 * (1 - (2 * xs / L) ** 2)
    S = np.stack([xs, -yd, np.full_like(xs, H)], -1)
    Pt = np.stack([xs, yd, np.full_like(xs, H)], -1)
    out += [np.stack([S[:-1], S[1:], Pt[1:]], 1), np.stack([S[:-1], Pt[1:], Pt[:-1]], 1)]
    t = np.concatenate(out)
    t = t[~np.all(np.abs(t[..., 1]) < 1e-9, axis=1)]  # 중심면(y=0)에 겹친 두께 0 면 제거
    return _orient_outward(t, np.array([0, 0, 0.7 * H]))


def _fake_reading(T0, a, b, sensor_err, imu_err):
    """가상 센서값: 실제 수면(T0,a,b) + 센서 높이 오차 + 자이로 장착 오차"""
    dist = XYZ[:, 2] - (T0 + a * XYZ[:, 0] + b * XYZ[:, 1]) - sensor_err
    roll = imu_err[0] + HEEL_SIGN * math.degrees(math.atan(b))
    pitch = imu_err[1] + TRIM_SIGN * math.degrees(math.atan(a))
    return dist, [roll, pitch]


def selftest():
    ok = True

    def check(name, got, ref, tol=0.003):
        nonlocal ok
        e = (got - ref) / ref
        good = abs(e) < tol
        ok &= good
        print(f"  {'OK ' if good else 'FAIL'} {name}: 계산 {got:,.1f} / 정답 {ref:,.1f}  ({100 * e:+.3f}%)")

    print("[1] 상자 선체 800×120×100, 트림·횡경사 있는 수면")
    box = Hull(_box(800, 120, 100), bow_at_plus_x=True, verbose=False)
    check("잠긴 부피 mm³", box.submerged(40, 0.01, 0.05)[0], 800 * 120 * 40)

    print("[2] 위그리 선형 L800 B120 D100")
    L, B, H = 800.0, 120.0, 100.0
    wig = Hull(_wigley(L, B, H), bow_at_plus_x=True, verbose=False)
    print(f"  닫힌 솔리드 판정: {wig.closed}")
    ok &= wig.closed
    I = lambda T: T - H / 3 * (1 - ((H - T) / H) ** 3)  # 단면 넓이 계수
    check("수평 흘수 50 mm 부피", wig.submerged(50)[0], B * 2 * L / 3 * I(50))
    x = np.linspace(-L / 2, L / 2, 200001)
    ref = np.trapezoid(B * (1 - (2 * x / L) ** 2) * I(50 + 0.02 * x), x)
    check("트림 1.15° 부피", wig.submerged(50, 0.02, 0)[0], ref)
    check("x=+60 반폭 mm (센서 y 자동 계산용)", wig.half_breadth(60.0, 70.0),
          B / 2 * (1 - (120 / L) ** 2) * (1 - ((H - 70) / H) ** 2))
    set_sensor_positions(wig)

    # 빈 배 / 추 150 g 올린 실제 수면 만들기
    empty = (50.0, -0.003, 0.002)
    target = wig.displacement_g(*empty) + 150
    a1, b1 = 0.001, -0.03                      # 추 때문에 자세도 변함 (횡경사 약 -1.7°)
    lo, hi = 40.0, 70.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if wig.displacement_g(mid, a1, b1) < target else (lo, mid)
    loaded = (lo, a1, b1)
    sensor_err = np.array([1.2, -0.8, 0.6, -1.5])   # 센서 높이를 잘못 잰 오차 [mm]
    imu_err = (0.4, -0.3)                          # 자이로 장착 기울기 [deg] (수평 보정 안 함)

    print("[3] 센서 높이 오차 + 자이로 장착 오차가 있는 상태에서 추 150 g")
    d0, i0 = _fake_reading(*empty, sensor_err, imu_err)
    corr, r0 = tare(wig, d0, i0)
    d1, i1 = _fake_reading(*loaded, sensor_err, imu_err)
    r1 = analyze(wig, d1, i1, None, corr)
    check("착빙량 g (보정 안 한 장착 오차 때문에 1 g 이내 차이)", r1["disp_g"] - r0["disp_g"], 150.0, tol=0.01)

    print(f"[4] 같은 조건 + 추 올린 뒤 {NAMES[1]} 센서 고장 (거리 3개 + 자이로)")
    d1b = d1.copy()
    d1b[1] = np.nan
    r1b = analyze(wig, d1b, i1, None, corr)
    check("착빙량 g ([3]과 같아야 함)", r1b["disp_g"] - r0["disp_g"], r1["disp_g"] - r0["disp_g"], tol=0.001)

    print("[5] 수평 보정 + 빈 배 질량까지 알 때 → 트림·횡경사·배수량 절댓값")
    corr, r0 = tare(wig, d0, i0, zero=list(imu_err), empty_mass=wig.displacement_g(*empty))
    r1 = analyze(wig, d1, i1, list(imu_err), corr)
    check("추 올린 배수량 g", r1["disp_g"], target, tol=0.001)
    check("횡경사 deg", r1["heel_deg"], math.degrees(math.atan(b1)), tol=0.001)
    print(f"  감도: 흘수 1 mm ≈ {grams_per_mm(wig, r0):.0f} g")

    print("\n모든 검증 통과" if ok else "\n검증 실패 항목 있음")
    return ok


if __name__ == "__main__":
    main()

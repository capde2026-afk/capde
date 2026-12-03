"""
bridge_ml.py — 센서 다리(bridge) + 물리 계산 착빙량 + 머신러닝 착빙 위치
=======================================================================
ESP32가 보내는 센서 값을 노트북에서 받아서
  1) CSV 원본 저장, InfluxDB(Grafana) 전송, ThingSpeak(홈페이지) 전송
  2) [물리 계산] 선체 STL + 흘수 4곳 + 자이로로 배수량을 계산해 착빙량(g) 구하기 (hull.stl 있을 때)
  3) [머신러닝] 학습 데이터 모으기 -> train_data.csv,  실시간으로 착빙 구역 예측
     m 한 번 = 실험 1번: 추를 매단 뒤 흔들림이 멎을 때까지 자동으로 기다렸다가 10초 측정하고,
     2초씩(예측할 때 평균 내는 길이와 같게) 잘라 5줄로 저장. 0.1초 원본은 train_raw.csv에 따로 저장

홈페이지(ThingSpeak)로 가는 값
  field7 zone  : 머신러닝이 예측한 착빙 구역 번호 (p로 예측을 켰을 때)
  field8 ice_g : 물리 계산 착빙량 (hull.stl과 빈 배 기준이 있을 때). 없으면 머신러닝 추정 착빙량

ESP32가 보내는 한 줄: time_ms,d3,d4,d5,d6,roll,pitch   (거리 mm, 각도 °, 센서를 못 찾으면 -1)
이 파일에는 토큰(열쇠)이 들어가므로 GitHub에 올리지 마세요.
COM 포트는 한 프로그램만 열 수 있으니 bridge.py / newbridge.py와 같이 켜지 마세요.

처음 한 번:  python -m pip install pyserial requests numpy pandas scikit-learn joblib
실행:        python bridge_ml.py
연습:        python bridge_ml.py --fake       (ESP32 없이 가짜 센서. 인터넷 전송·물리 계산 꺼짐)
자이로 수평 보정 (한 번만):  python bridge_ml.py --imu-zero
계산식 검증 (센서 없이):     python bridge_ml.py --selftest
학습:        python train_model.py train_data.csv

[명령]  (글자 입력 후 Enter)
  z     : 빈 배 기준 잡기 (추를 모두 내리고 수면이 잔잔할 때) - 머신러닝 영점 + 물리 계산 기준 같이
  m     : 학습 데이터 측정 -> 정답 입력 -> 추 매달고 Enter = 바로 측정(출렁임 포함)
                                              w Enter = 흔들림 멎을 때까지 기다렸다 측정
          -> 10초 측정 -> 2초씩 5줄로 저장 (각 줄에 잔잔/출렁임 표시, 물리 계산 검증도 같이 기록)
  150   : (숫자) 추를 올린 상태에서 물리 계산만 검증 -> 5초 평균으로 계산값과 실제 무게 비교
  p     : 실시간 예측 켜기/끄기 (icing_model.joblib 필요)
  v     : 지금 센서값과 상태 보기
  q     : 종료
"""
import csv
import json
import math
import os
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
    raise SystemExit("numpy가 없습니다:  python -m pip install numpy")

# ===== 연결 설정 (여기만 고치면 됩니다) =====
SERIAL_PORT = "COM4"  # 블루투스 '송신' 포트. 비워두고 실행하면 연결할 수 있는 포트 목록을 보여줍니다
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
# 안 쓸 거리센서 (수면을 불안정하게 읽는 센서). 이름을 넣으면 머신러닝·물리 계산·InfluxDB·홈페이지 전송에서 모두 빠짐
#   csv 폴더의 원본 data_*.csv에는 그대로 저장됨. 다시 쓰려면 DROP_SENSORS = []
DROP_SENSORS = []          # 예: ["d3"] 이면 d3을 뺌
for _k in DROP_SENSORS:
    SENSORS.pop(_k, None)

# ===== 거리센서 보정 =====
# 오프셋 [mm] = (배를 평평한 바닥에 두고 읽은 값) - (자로 잰 렌즈~바닥 거리). 읽은 값에서 이만큼 뺍니다
#   12/3 바닥 측정값 d3 102, d4 99, d5 74, d6 90 에서 렌즈~바닥을 70 mm로 보고 계산 → 자로 재서 다르면 고치기
#   (머신러닝은 z 기준 변화량만 쓰므로 오프셋이 있어도 상쇄됨. 물리 계산·홈페이지 표시값에 필요)
DIST_OFFSET = {"d3": 32.0, "d4": 29.0, "d5": 4.0, "d6": 20.0}

# ===== 거리센서 고정값 모드 (예비용) =====
# 물 위에서 거리센서가 수면을 제대로 못 잡으면 True → 실측 대신 고정값 사용 (사실상 자이로만으로 판단)
USE_FIXED_DIST = False
EMPTY_DRAFT_MM = 25.0   # ★ 빈 배 흘수 = 배 바닥(용골) → 수면 [mm]. 배 옆면에 자를 대고 물에 잠긴 깊이를 재서 넣으세요
                        #   (지금 25는 사진으로 어림한 임시값)
# 센서 → 수면 거리 = 센서 높이(SENSOR_Z, 바닥에서 70 mm) - 흘수  → 네 센서 모두 같은 값
# 센서마다 렌즈에서 수면까지 자로 직접 잰 값이 있으면 아래 줄 대신 숫자로 바로 넣어도 됩니다
#   예: FIXED_DIST = {"d3": 44.0, "d4": 46.0, "d5": 45.0, "d6": 43.0}
# ※ 수조 물 깊이(12.5 cm)는 이 거리와 상관없음 (배가 떠 있으니 수면까지 거리는 흘수로만 정해짐)
#   - 머신러닝: 흘수 변화가 늘 0이 되므로 사실상 자이로(roll, pitch)만으로 학습·예측
#   - 물리 계산(착빙 무게): 흘수가 안 변해 늘 0 g이 나오므로 자동으로 꺼짐 → 홈페이지 착빙량은 머신러닝 추정값
#   - 학습 데이터는 train_data_fixed.csv에 따로 모음 (실측 데이터와 섞이지 않게)
#   - csv 폴더의 원본 data_*.csv에는 센서 실제값이 그대로 저장됨 (나중에 비교용)
FIXED_DIST = {n: SENSOR_Z - EMPTY_DRAFT_MM for n in SENSORS} if USE_FIXED_DIST else None

# 자이로(MPU6050, 선체 중앙): X축 화살표를 선수 쪽으로 붙였다고 가정
#   roll = 횡경사(좌우 기울기), pitch = 트림(앞뒤 기울기)
USE_IMU = True
HEEL_SIGN = -1   # 좌현이 내려갈 때 roll이 +로 나오면 +1, -로 나오면 -1  (12/3 추 실험: 좌현에 추 → roll 감소 → -1)
TRIM_SIGN = -1   # 선수가 내려갈 때 pitch가 +로 나오면 +1, -로 나오면 -1  (12/3 추 실험: 선수에 추 → pitch 감소 → -1)
DRAFT_SIGMA_MM = 0.5     # 두 센서를 합칠 때 가중치: 거리센서 흘수 오차 추정 [mm]
IMU_SIGMA_DEG = 0.1      #                          자이로 각도 오차 추정 [deg]

WINDOW_SEC = 5.0          # 최근 몇 초 값을 평균 내서 계산할지
VALID_RANGE = (10, 400)   # 이 범위 밖 거리값은 버림 [mm] (-1, VL53L0X 오류값 8190 등 제거)
TARE_FILE = "tare.json"           # z로 잡은 빈 배 기준 (다음 실행 때 자동으로 불러옴)
IMU_ZERO_FILE = "imu_zero.json"   # --imu-zero 결과

NAMES = list(SENSORS)
SIDE = np.array([+1.0 if SENSORS[n][1] == "좌" else -1.0 for n in NAMES])   # 좌현 +, 우현 -
XYZ = np.array([[SENSORS[n][0], np.nan, SENSORS[n][2]] for n in NAMES])   # y는 선체를 읽은 뒤 채움

# ===== 머신러닝 설정 =====
ZERO_SEC = 5            # 빈 배 기준 측정 시간 [초] (물리 계산도 5초 평균을 씀)
PRED_WINDOW_SEC = 2     # 예측할 때 최근 몇 초를 평균낼지
PRINT_PRED_EVERY = 3    # 예측 결과를 화면에 몇 초마다 보여줄지
MODEL_FILE = "icing_model.joblib"
FAKE = "--fake" in sys.argv
_SUFFIX = (("_fake" if FAKE else "") + ("_fixed" if FIXED_DIST else "")   # 연습·고정값·센서 뺀 데이터는 따로!
           + "".join(f"_no_{k}" for k in DROP_SENSORS))
TRAIN_FILE = f"train_data{_SUFFIX}.csv"
RAW_FILE = f"train_raw{_SUFFIX}.csv"       # m 할 때 0.1초 원본 (흔들리는 구간 포함, 그래프용)

# m(학습 데이터 측정) 한 번 = 실험 1번
MEASURE_SEC = 10        # 흔들림이 멎은 뒤 측정 시간 [초]
TRAIN_WINDOW_SEC = PRED_WINDOW_SEC   # 측정 구간을 이 길이로 잘라 한 줄씩 저장 (10초 / 2초 = 5줄)
#   -> 예측할 때(최근 2초 평균)와 같은 조건의 값으로 학습. 0.1초 한 점은 잡음이 커서 그대로 쓰지 않음
#      (이 배는 흘수 1 mm ≈ 75 g 이라 거리센서 1~2 mm 잡음도 크게 작용)
# 흔들림 자동 대기: 최근 SETTLE_CHECK_SEC초 동안의 흔들림(표준편차)이 빈 배(z) 때 흔들림의
#                   SETTLE_K배 이하인 상태가 SETTLE_HOLD_SEC초 이어지면 '멎음'으로 보고 측정 시작
SETTLE_CHECK_SEC = 2.0
SETTLE_HOLD_SEC = 2
SETTLE_K = 2.0
SETTLE_FLOOR = {"ang": 0.05, "dist": 1.0}   # 아무리 조용해도 이 정도 흔들림은 허용 [°, mm]
SETTLE_MAX_SEC = 30     # 이만큼 기다려도 안 멎으면 그래도 측정할지 물어봄

# m 측정 방식 (추 매달고 Enter 칠 때 w / b 를 붙여 그때그때 바꿀 수도 있음)
WAIT_FOR_CALM = False   # False: Enter 치자마자 바로 측정 → 출렁이는 구간도 학습 데이터로 저장 (w Enter = 기다렸다 측정)
                        # True : 흔들림이 멎을 때까지 기다렸다가 측정                    (b Enter = 바로 측정)
DEBUG = True            # 측정 중 매초 영점 대비 변화(Δ)·흔들림(±)·못 읽은 값 개수(✗), 끝나면 2초 구간별 표까지 보여줌

# 착빙 구역 번호 = 홈페이지 index.html의 CONFIG.ZONES 순서 (0 = 착빙 없음)
ZONES = {1: "stern_port", 2: "mid_port", 3: "bow_port",
         4: "stern_stbd", 5: "mid_stbd", 6: "bow_stbd", 0: "none"}
ZONE_KO = {0: "없음", 1: "선미 좌현", 2: "중앙 좌현", 3: "선수 좌현",
           4: "선미 우현", 5: "중앙 우현", 6: "선수 우현"}
ZONE_NUM = {name: n for n, name in ZONES.items()}
LEVELS = (1, 2, 3)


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


class TSSender(ThingSpeakSender):
    """ThingSpeak 전송 + 구역 번호는 평균 내지 않고 마지막 값으로 보냄"""
    def add(self, rec):
        if "zone" in rec:
            self.sums["zone"], self.counts["zone"] = float(rec["zone"]), 1
            rec = {k: v for k, v in rec.items() if k != "zone"}
        super().add(rec)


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
        self.ref = None
        if not os.path.exists(STL_PATH):
            print(f"물리 계산(착빙 무게): 꺼짐 ({STL_PATH} 없음 — Rhino에서 닫힌 솔리드 STL로 내보내 이 폴더에 두세요)")
            return
        self.hull = Hull(load_stl(STL_PATH))
        set_sensor_positions(self.hull)
        self.on = True
        self.samples = deque()           # (pc시각, [거리 4개], roll, pitch)
        self.zero = load_imu_zero() if USE_IMU else None
        if USE_IMU and self.zero is None:
            print("  (자이로 수평 보정 파일 없음 — 착빙량 계산은 괜찮고, 트림·횡경사 절댓값에만 작은 오차)")
        self.ref = self._load_tare()     # 빈 배 기준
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

    # --- 값 모으기 (handle_line에서 lock을 잡은 채로 부름) ---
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
        with lock:                       # 값 받는 스레드가 동시에 추가하므로 잠깐 잠그고 복사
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

    # --- z(빈 배 기준) / 검증: start 이후 모인 값으로 바로 계산 ---
    def finish(self, kind, start, true_w=None):
        """kind = 'tare'(빈 배 기준) 또는 'check'(검증). 검증이면 계산한 착빙량[g] 반환"""
        try:
            dist, imu, n = self.means(start)
            if kind == "tare":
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
                print(f"  [물리 계산 빈 배 기준 저장] ({n}줄) 센서별 높이 보정 {txt} mm | 배수량 {r0['disp_g']:.1f} g"
                      f" | 감도: 흘수 1 mm ≈ {grams_per_mm(self.hull, r0):.0f} g")
                if np.nanmax(np.abs(corr)) > 5:
                    print("  ⚠ 보정값이 5 mm 넘음 → SENSOR_Z·센서 위치 값이나 센서 장착을 확인하세요")
                self._log("빈배기준", r0, 0.0)
                return None
            if not self.ref:
                print("  [물리 계산] 빈 배 기준이 없어 검증을 건너뜀 (z 먼저)")
                return None
            r = analyze(self.hull, dist, imu, self.zero, self.ref["corr"])
            ice = r["disp_g"] - self.ref["disp0_g"]
            err = ice - true_w
            pct = f" = {100 * err / true_w:+.1f}%" if true_w else ""
            print(f"  [물리 계산 검증] 계산 {ice:.1f} g / 실제 {true_w:g} g → 오차 {err:+.1f} g{pct}"
                  f"  (트림 {r['trim_deg']:+.2f}°, 횡경사 {r['heel_deg']:+.2f}°)")
            self._log("검증", r, ice, true_w)
            return float(ice)
        except RuntimeError as e:
            print("  [물리 계산 실패]", e)
            return None

    # --- 1초마다 호출 ---
    def update(self, ts_ms):
        """최근 WINDOW_SEC초 평균으로 계산 → InfluxDB에 보낼 한 줄 (계산 못 하면 None)"""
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
        r = self.result
        if r is None:
            return f"계산 대기 ({self.error})"
        s = f"흘수 {r['T_mid']:.1f}mm 트림 {r['trim_deg']:+.2f}° 횡경사 {r['heel_deg']:+.2f}° 배수량 {r['disp_g']:.0f}g"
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
            print("물리 계산 빈 배 기준 없음 → 추를 모두 내린 상태에서 z 입력")
            return None
        with open(TARE_FILE, encoding="utf-8") as f:
            ref = json.load(f)
        if (set(ref.get("corr", {})) != set(NAMES) or ref.get("zero") != self.zero
                or ref.get("xyz") != np.round(XYZ, 1).tolist()):
            print("저장된 빈 배 기준이 지금 설정(센서 이름·위치·자이로 보정)과 달라 쓰지 않습니다 → z 로 다시 잡으세요")
            return None
        ref["corr"] = np.array([np.nan if ref["corr"][n] is None else ref["corr"][n] for n in NAMES])
        print(f"물리 계산 빈 배 기준 불러옴 ({ref['time']}) — 배 상태가 바뀌었으면 z 로 다시 잡으세요")
        return ref

    def close(self):
        if self.on:
            self.fp.close()


# ===== 자이로 수평 보정 (python bridge_ml.py --imu-zero) =====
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


# ===== 프로그램 안에서 같이 쓰는 값 =====
lock = threading.Lock()               # 센서 값 목록·전송 대기열을 여러 스레드가 같이 쓰므로
calc_lock = threading.Lock()          # 물리 계산(계산 CSV 기록 포함)을 한 번에 하나씩만
samples = deque(maxlen=6000)          # 최근 측정값 (받은 시각, {이름: 값}) 약 10분치
influx_buf = []                       # InfluxDB로 보낼 줄
info = {"columns": list(COLUMNS), "last_msg": {}, "received": 0, "connected_at": None}
baseline = None                       # 머신러닝 빈 배 영점 {이름: 값}
calm = None                           # 빈 배(z) 때 센서별 흔들림(잡음) 크기 {이름: 표준편차} — 흔들림 자동 대기 기준
model = None                          # 예측용 모델 (p 명령으로 불러옴)
calc = None                           # 물리 계산기 (main에서 만듦)
running = True
use_influx = (not FAKE) and bool(TOKEN) and not TOKEN.startswith("여기에")
ts = None
if not FAKE and THINGSPEAK_WRITE_KEY and not THINGSPEAK_WRITE_KEY.startswith("여기에"):
    ts = TSSender()


def phys():
    """물리 계산이 켜져 있으면 계산기, 아니면 None"""
    return calc if (calc is not None and calc.on) else None


def report(kind, msg):
    """같은 종류의 상태 메시지는 바뀌었을 때만 화면에 출력 (명령 입력이 덜 방해받게)"""
    if info["last_msg"].get(kind) != msg:
        info["last_msg"][kind] = msg
        print(f"\n  [{time.strftime('%H:%M:%S')}] {msg}")


# ===== 연습용 가짜 ESP32 =====
class FakeESP32:
    """정역학 공식으로 ESP32 출력(time_ms,d3,d4,d5,d6,roll,pitch)을 흉내 냄"""
    DISP, AWP, GM, GML, KG, DECK_Z = 3.0, 0.077, 0.020, 0.90, 0.06, 0.08
    SENSOR_XY = {"d3": (0.30, -0.06), "d4": (0.30, 0.06), "d5": (-0.30, -0.06), "d6": (-0.30, 0.06)}
    BASE = {"d3": 52.0, "d4": 50.0, "d5": 49.0, "d6": 51.0}
    ZONE_XY = {"bow_port": (0.25, -1), "bow_stbd": (0.25, 1), "mid_port": (0.0, -1),
               "mid_stbd": (0.0, 1), "stern_port": (-0.25, -1), "stern_stbd": (-0.25, 1)}
    HEIGHT = {1: 0.02, 2: 0.05, 3: 0.08}

    def __init__(self):
        self.rng = np.random.default_rng()
        self.state = (0.0, 0.0, 0.0, 0.0)
        self.t0 = time.time()
        self.t_hang = None        # 추를 매단 시각 (그때부터 몇 초 동안 출렁임)
        self.header_sent = False

    def set_scenario(self, zone, w_g, level):
        if zone == "none":
            self.state = (0.0, 0.0, 0.0, 0.0)
        else:
            cx, side = self.ZONE_XY[zone]
            self.state = (w_g / 1000, cx + self.rng.uniform(-0.07, 0.07),
                          side * self.rng.uniform(0.01, 0.055), self.HEIGHT[level])
            self.t_hang = time.time()

    def readline(self):
        if not self.header_sent:
            self.header_sent = True
            return "time_ms,d3,d4,d5,d6,roll,pitch"
        time.sleep(0.1)
        w, x, y, h = self.state
        total = self.DISP + w
        gm = self.GM - w * (self.DECK_Z + h - self.KG) / total
        sink = w / (1000 * self.AWP)
        t_heel, t_trim = w * y / (total * gm), w * x / (total * self.GML)
        n = self.rng.normal
        osc = 0.0                 # 추를 매단 직후 출렁임 (약 3초에 걸쳐 줄어듦)
        if self.t_hang is not None:
            s = time.time() - self.t_hang
            osc = math.exp(-s / 1.5) * math.sin(2 * math.pi * s / 1.2)
        ds = [self.BASE[k] - (sink + sx * t_trim + sy * t_heel) * 1000 + n(0, 2.0) + 4.0 * osc * np.sign(sy)
              for k, (sx, sy) in self.SENSOR_XY.items()]
        roll = np.degrees(np.arctan(t_heel)) + 0.3 + n(0, 0.1) + 1.5 * osc
        pitch = np.degrees(np.arctan(t_trim)) - 0.2 + n(0, 0.1) + 0.4 * osc
        ms = int((time.time() - self.t0) * 1000)
        return f"{ms}," + ",".join(f"{d:.0f}" for d in ds) + f",{roll:.2f},{pitch:.2f}"


fake = FakeESP32() if FAKE else None


# ===== ESP32 값 받기 (백그라운드) =====
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
raw_file = raw_writer = None     # main()에서 엶
last_flush = 0.0


def open_raw_csv():
    os.makedirs(CSV_FOLDER, exist_ok=True)
    path = os.path.join(CSV_FOLDER, ("fake_" if FAKE else "") + f"data_{STAMP}.csv")
    f = open(path, "w", newline="", encoding="utf-8-sig")   # 엑셀에서 한글 안 깨지게
    w = csv.writer(f)
    w.writerow(["pc_time"] + info["columns"])
    print(f"원본 CSV 저장 위치: {os.path.abspath(path)}")
    return f, w


def handle_line(text):
    global last_flush
    if not text:
        return
    if text.startswith("time_ms"):                 # ESP32 제목 줄 -> 값 순서 자동 맞춤
        cols = text.split(",")
        if cols != info["columns"]:
            info["columns"] = cols
            raw_writer.writerow(["pc_time"] + cols)
        return
    rec = parse_line(text, info["columns"])
    if rec is None:
        if not text[0].isdigit():
            print(f"\n  ESP32: {text}")              # 'Sensor 3 OK' 같은 안내 문구
        return
    for k in DROP_SENSORS:                            # 안 쓰는 거리센서는 빼기 (원본 CSV엔 남음)
        rec.pop(k, None)
    if not FAKE:                                      # 거리센서 오프셋 보정 (-1 = 센서 없음은 그대로)
        for k, off in DIST_OFFSET.items():
            if k in rec and rec[k] >= 0:
                rec[k] -= off
    if FIXED_DIST:                                    # 거리센서 고정값 모드: 실측 거리 대신 고정값
        rec.update(FIXED_DIST)                        # (아래 원본 CSV는 text 그대로라 실측값이 남음)
    now = datetime.now()
    raw_writer.writerow([now.isoformat(timespec="milliseconds")] + text.split(","))
    if time.time() - last_flush > 1:                  # 1초마다 파일에 확실히 기록
        raw_file.flush()
        last_flush = time.time()
    line = to_line_protocol(rec, int(now.timestamp() * 1000))
    c = phys()
    with lock:
        samples.append((time.time(), rec))
        info["received"] += 1
        if use_influx and line:
            influx_buf.append(line)
        if ts:
            ts.add(rec)
        if c:
            c.add(rec)


def reader_loop():
    if FAKE:
        while running:
            handle_line(fake.readline())
        return
    import serial
    while running:
        try:
            with serial.Serial(SERIAL_PORT, BAUD, timeout=1) as ser:
                info["connected_at"] = time.time()
                report("serial", f"{SERIAL_PORT} 연결됨. ESP32 값을 받는 중")
                while running:
                    handle_line(ser.readline().decode("utf-8", errors="ignore").strip())
        except serial.SerialException as e:
            info["connected_at"] = None
            report("serial", f"{SERIAL_PORT} 연결 실패: {e}\n"
                             "  포트 번호, 블루투스 연결, 아두이노 시리얼 모니터가 꺼져 있는지 확인하세요. 3초마다 다시 시도합니다.")
            time.sleep(3)


# ===== 평균·영점·머신러닝 입력값 계산 =====
def recent(seconds):
    with lock:
        cut = time.time() - seconds
        return [r for t, r in samples if t >= cut]


def is_dist(name):
    return name.startswith("d") and name[1:].isdigit()


def mean_rec(recs):
    """여러 측정값의 평균. 거리센서 오류값(-1, 8190 등)은 빼고, 튀는 값도 빼고 평균"""
    out = {}
    for k in recs[-1]:
        if k == "time_ms":
            continue
        vals = np.array([r[k] for r in recs if k in r], dtype=float)
        if is_dist(k):
            vals = vals[(vals >= VALID_RANGE[0]) & (vals <= VALID_RANGE[1])]
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            out[k] = np.nan
        elif len(vals) < 3:
            out[k] = float(vals.mean())
        else:
            out[k] = robust_mean(vals, 2.0 if is_dist(k) else 0.5)
    return out


def features_from(avg, base):
    """영점 대비 변화량 = 머신러닝 모델 입력값"""
    f = {"roll_deg": avg["roll"] - base["roll"], "pitch_deg": avg["pitch"] - base["pitch"]}
    for k in avg:
        if is_dist(k):
            f[f"draft_{k}"] = base.get(k, np.nan) - avg[k]   # 수면까지 거리가 줄면 = 흘수 증가(+)
    return f


PHASE_KO = {"calm": "잔잔", "moving": "출렁임"}


def calm_limits():
    """'잔잔' 기준 = 빈 배(z) 때 흔들림 × SETTLE_K (아무리 작아도 SETTLE_FLOOR 이상)"""
    return {k: max(SETTLE_K * v, SETTLE_FLOOR["dist" if is_dist(k) else "ang"])
            for k, v in (calm or {}).items() if np.isfinite(v)}


def motion_state(recs):
    """roll·pitch 흔들림이 '잔잔' 기준 이하면 'calm', 하나라도 넘으면 'moving'"""
    thr, w = calm_limits(), wobble(recs)
    for k in ("roll", "pitch"):
        if k in thr and np.isfinite(w.get(k, np.nan)) and w[k] > thr[k]:
            return "moving"
    return "calm"


def debug_line(recs, base=None):
    """1초치 값 → '[출렁임] 10개 | roll +2.51°(Δ-0.36 ±0.12) ... | d4 43(흘수Δ+3.0 ±1.2 ✗2) ...'
    Δ = 빈 배(z) 대비 변화 (학습에 들어가는 값),  ± = 1초 동안 흔들림,  ✗ = 범위 밖이라 버린 값 개수"""
    m, w = mean_rec(recs), wobble(recs)
    ang = []
    for k in ("roll", "pitch"):
        extra = ([f"Δ{m[k] - base[k]:+.2f}"] if base else []) + \
                ([f"±{w[k]:.2f}"] if np.isfinite(w.get(k, np.nan)) else [])
        ang.append(f"{k} {m[k]:+.2f}°" + (f"({' '.join(extra)})" if extra else ""))
    ds = []
    for k in m:
        if not is_dist(k):
            continue
        raw = np.array([r[k] for r in recs if k in r], dtype=float)
        bad = int(np.sum(~((raw >= VALID_RANGE[0]) & (raw <= VALID_RANGE[1]))))
        if not np.isfinite(m[k]):
            ds.append(f"{k} --(✗{bad} 전부 못 읽음)")
            continue
        extra = ([f"흘수Δ{base[k] - m[k]:+.1f}"] if base and np.isfinite(base.get(k, np.nan)) else []) + \
                ([f"±{w[k]:.1f}"] if np.isfinite(w.get(k, np.nan)) else []) + ([f"✗{bad}"] if bad else [])
        ds.append(f"{k} {m[k]:.0f}" + (f"({' '.join(extra)})" if extra else ""))
    tag = f"[{PHASE_KO[motion_state(recs)]}] " if calm else ""
    return f"{tag}{len(recs)}개 | " + "  ".join(ang) + (" | " + "  ".join(ds) if ds else "")


def gather(seconds, label, debug=False, base=None):
    """지금부터 seconds초 동안 값을 모으면서 1초마다 진행 상황 출력 (debug면 자세히)"""
    t0 = time.time()
    for i in range(int(seconds)):
        time.sleep(1)
        recs = recent(1)
        if recs and debug:
            print(f"  {label} {i + 1}/{int(seconds)}초  {debug_line(recs, base)}")
        elif recs:
            m = mean_rec(recs)
            ds = "  ".join(f"{k} {m[k]:.0f}" for k in m if is_dist(k))
            print(f"  {label} {i + 1}/{int(seconds)}초  roll {m['roll']:+.2f}°  pitch {m['pitch']:+.2f}°  {ds} mm  ({len(recs)}개/초)")
        else:
            print(f"  {label} {i + 1}/{int(seconds)}초  ! 값이 안 들어와요 (ESP32 전원·연결 확인)")
    with lock:
        return [r for t, r in samples if t >= t0]


def nan_names(d):
    return [k for k, v in d.items() if v is None or np.isnan(v)]


def since(t_from, t_to=None):
    """t_from 이후(그리고 t_to 이전)에 받은 값 → [(받은 시각, {이름: 값}), ...]"""
    with lock:
        return [(t, r) for t, r in samples if t >= t_from and (t_to is None or t < t_to)]


def wobble(recs):
    """센서별 흔들림 크기 = 튀는 값에 강한 표준편차 (1.4826 × 중앙값 절대편차)"""
    out = {}
    for k in (recs[-1] if recs else {}):
        if k == "time_ms":
            continue
        vals = np.array([r[k] for r in recs if k in r], dtype=float)
        if is_dist(k):
            vals = vals[(vals >= VALID_RANGE[0]) & (vals <= VALID_RANGE[1])]
        vals = vals[np.isfinite(vals)]
        out[k] = float(1.4826 * np.median(np.abs(vals - np.median(vals)))) if len(vals) >= 5 else np.nan
    return out


def wobble_text(w):
    ang = "  ".join(f"{k} ±{w[k]:.2f}°" for k in ("roll", "pitch") if np.isfinite(w.get(k, np.nan)))
    ds = [v for k, v in w.items() if is_dist(k) and np.isfinite(v)]
    return ang + (f"  거리 ±{max(ds):.1f}mm" if ds else "")


def wait_settle():
    """추를 매단 뒤 흔들림이 멎을 때까지 기다림 → 기다린 시간[초], 취소하면 None"""
    thr = calm_limits()
    print(f"  흔들림이 멎을 때까지 기다려요 (기준 {wobble_text(thr)} 이하가 {SETTLE_HOLD_SEC}초 이어지면 측정 시작)")
    t_start, still = time.time(), 0
    while True:
        time.sleep(1)
        waited = time.time() - t_start
        w = wobble(recent(SETTLE_CHECK_SEC))
        over = {k: w[k] / thr[k] for k in thr if np.isfinite(w.get(k, np.nan))}
        if not over:
            still = 0
            print(f"  흔들림 확인 {waited:.0f}초  ! 값이 안 들어와요 (ESP32 전원·연결 확인)")
        else:
            worst = max(over, key=over.get)
            ok = over[worst] <= 1.0
            still = still + 1 if ok else 0
            print(f"  흔들림 확인 {waited:.0f}초  {wobble_text(w)}  -> {'잔잔' if ok else f'출렁임({worst})'}")
            if still >= SETTLE_HOLD_SEC:
                print(f"  흔들림 멎음 ({waited:.0f}초 기다림) -> 측정 시작")
                return waited
        if waited >= SETTLE_MAX_SEC:
            if input(f"  {SETTLE_MAX_SEC}초가 지나도 안 멎어요. 그래도 측정할까요? (Enter 측정 / n 취소): ").strip().lower() == "n":
                return None
            return waited


# ===== 명령: z 빈 배 기준 =====
def cmd_zero():
    global baseline, calm
    if fake:
        fake.set_scenario("none", 0, 0)
    input("추를 모두 내리고 물이 잔잔해지면 Enter")
    t0 = time.time()
    recs = gather(ZERO_SEC, "빈 배 기준", debug=DEBUG)
    if not recs:
        print("  ! 실패: 값이 안 들어왔어요")
        return
    c = phys()
    if c:                                          # 물리 계산 기준 (센서 3개만 살아 있어도 됨)
        with calc_lock:
            c.finish("tare", t0)
    avg = mean_rec(recs)
    if nan_names(avg):
        print(f"  ! 머신러닝 영점 실패 — 이 센서 값이 없어요: {', '.join(nan_names(avg))}. 연결 확인 후 다시 z")
        return
    baseline = avg
    calm = wobble(recs)                            # 잔잔할 때 센서 잡음 크기 -> m 의 흔들림 자동 대기 기준
    print(f"  머신러닝 영점 완료  |  빈 배 흔들림(센서 잡음): {wobble_text(calm)}")
    if calm.get("roll", 0) > 0.3 or calm.get("pitch", 0) > 0.3 or max(
            [v for k, v in calm.items() if is_dist(k) and np.isfinite(v)] or [0]) > 5:
        print("  ! 빈 배가 아직 출렁이는 것 같아요. 물이 완전히 잔잔해진 뒤 z 를 다시 하면 측정 기준이 더 정확해져요")


# ===== 명령: m 학습 데이터 측정 =====
def ask_label():
    print("  구역: " + "  ".join(f"{n} {ZONE_KO[n]}" for n in range(7)))
    text = input("정답 입력 (구역번호, 무게g, 단수  예: 3, 100, 2  /  추 없으면 0  /  취소 Enter): ")
    parts = text.replace(",", " ").split()
    if not parts:
        return None
    try:
        num = int(parts[0]) if parts[0].isdigit() else ZONE_NUM[parts[0]]
        if num == 0:
            return "none", 0.0, 0
        zone = ZONES[num]
        w_g = float(parts[1]) if len(parts) > 1 else float(input("무게(g): "))
        level = int(parts[2]) if len(parts) > 2 else int(input("정글짐 단수(1~3): "))
        if w_g <= 0 or level not in LEVELS:
            raise ValueError
    except (KeyError, ValueError):
        print("  ! 구역번호는 0~6, 무게는 양수, 단수는 1~3")
        return ask_label()
    return zone, w_g, level


def is_feature(col):
    return col in ("roll_deg", "pitch_deg") or col.startswith("draft_")


def append_rows(path, rows, check_features=False):
    """CSV 끝에 여러 줄 추가. 파일이 이미 있으면 그 파일의 열 순서를 그대로 따름 (없는 칸은 빈칸)"""
    fields = list(rows[0])
    header = None
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            header = next(csv.reader(f), None)
    if header:
        if check_features and {c for c in header if is_feature(c)} != {c for c in fields if is_feature(c)}:
            print(f"  ! {path}의 센서 열이 지금 센서 구성과 달라요.\n"
                  f"    파일: {header}\n    지금: {fields}\n"
                  "    센서 구성이 바뀌었다면 파일 이름을 바꿔 두고 새로 모으세요.")
            return False
        new_cols = [c for c in fields if c not in header]
        fields = header + new_cols
    while True:
        try:
            if header and len(fields) > len(header):   # 새 칸(예: phase)이 생김 → 기존 줄은 그 칸을 빈칸으로 두고 다시 씀
                with open(path, encoding="utf-8-sig") as f:
                    old = list(csv.DictReader(f))
                with open(path, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval="")
                    w.writeheader()
                    w.writerows(old)
                header = fields
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval="")
                if not header:
                    w.writeheader()
                w.writerows(rows)
            return True
        except PermissionError:
            if input(f"  ! {path}이 엑셀에서 열려 있어요. 닫고 Enter (포기: n): ").strip() == "n":
                return False


def show_train_progress():
    """구역별 실험 횟수 (time 이 같은 줄 = 한 번의 m 에서 나온 줄)"""
    if not os.path.exists(TRAIN_FILE):
        return
    with open(TRAIN_FILE, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    trials = {}
    for i, r in enumerate(rows):
        trials.setdefault(r.get("zone"), set()).add(r.get("time") or i)
    n = sum(len(s) for s in trials.values())
    print(f"  {TRAIN_FILE} 지금까지 실험 {n}번 ({len(rows)}줄): "
          + ", ".join(f"{ZONE_KO[k]} {len(trials.get(ZONES[k], ()))}번" for k in range(7)))


def feat_text(feats):
    return "  ".join(f"{k} {v:+.2f}" if "deg" in k else f"{k} {v:+.1f}mm" for k, v in feats.items())


def cmd_measure():
    if baseline is None:
        print("  ! 먼저 z로 빈 배 기준을 잡으세요")
        return
    label = ask_label()
    if label is None:
        return
    zone, w_g, level = label
    hint = ("Enter = 바로 측정(출렁임 포함) / w Enter = 잔잔해질 때까지 기다렸다 측정" if not WAIT_FOR_CALM
            else "Enter = 잔잔해질 때까지 기다렸다 측정 / b Enter = 바로 측정(출렁임 포함)")
    ans = input(("추를 매달고 손을 뗀 뒤 " if zone != "none" else "추 없이 그대로 ") + hint + ": ").strip().lower()
    wait = ans == "w" or (WAIT_FOR_CALM and ans != "b")
    t_hang = time.time()
    if fake:
        fake.set_scenario(zone, w_g, level)

    # 1) (기다리는 방식이면) 흔들림이 멎을 때까지 기다리기
    if wait:
        waited = wait_settle()
        if waited is None:
            print("  취소했어요")
            return
    else:
        print("  바로 측정 시작 — 출렁이는 구간도 학습 데이터에 들어가요 (구간마다 잔잔/출렁임 표시)")

    # 2) MEASURE_SEC초 측정
    t0 = time.time()
    t1 = t0 + MEASURE_SEC
    gather(MEASURE_SEC, "측정", debug=DEBUG, base=baseline)
    pairs = since(t0, t1)
    if not pairs:
        print("  ! 측정 실패: 값이 안 들어왔어요")
        return
    feats = features_from(mean_rec([r for _, r in pairs]), baseline)
    print(f"\n  결과({MEASURE_SEC}초 평균, 영점 대비): {feat_text(feats)}")
    calc_ice = None
    c = phys()
    if c:                                          # 같은 측정 구간으로 물리 계산 검증도 같이
        with calc_lock:
            calc_ice = c.finish("check", t0, w_g)
    if nan_names(feats):
        print(f"  ! {', '.join(nan_names(feats))} 값이 없어서 학습에 쓸 수 없어요. 센서 확인 후 다시 측정하세요")
        return

    # 3) 측정 구간을 TRAIN_WINDOW_SEC초씩 잘라 구간마다 평균 -> 한 줄씩
    wins = []
    for i in range(max(1, int(MEASURE_SEC // TRAIN_WINDOW_SEC))):
        a = t0 + i * TRAIN_WINDOW_SEC
        chunk = [r for t, r in pairs if a <= t < a + TRAIN_WINDOW_SEC]
        if len(chunk) >= 5:
            f = features_from(mean_rec(chunk), baseline)
            if not nan_names(f):
                wins.append((i + 1, f, len(chunk), motion_state(chunk), wobble(chunk)))
            elif DEBUG:
                print(f"  구간 {i + 1}: {', '.join(nan_names(f))} 값을 못 읽어서 이 구간은 뺌")
        elif DEBUG:
            print(f"  구간 {i + 1}: 값이 {len(chunk)}개뿐이라 뺌 (5개 이상 필요)")
    if not wins:
        print("  ! 구간마다 값이 너무 적어요 (블루투스 끊김?). 다시 측정하세요")
        return
    if DEBUG:
        cols = list(wins[0][1])
        print(f"  [{TRAIN_WINDOW_SEC:g}초 구간별 값 — 이 줄들이 학습 데이터로 저장됨, 영점 대비]")
        print("   구간 개수  상태    roll±  " + " ".join(f"{c:>10s}" for c in cols))
        for i, f, n, ph, w in wins:
            print(f"   {i:>3d} {n:>4d}  {PHASE_KO[ph]:<4s} {w.get('roll', np.nan):6.2f}  "
                  + " ".join(f"{f[c]:>+10.2f}" for c in cols))
    spread_mm = max((max(f[k] for _, f, *_ in wins) - min(f[k] for _, f, *_ in wins)
                     for k in feats if k.startswith("draft_")), default=0)
    spread_deg = max((max(f[k] for _, f, *_ in wins) - min(f[k] for _, f, *_ in wins)
                      for k in feats if k.endswith("_deg")), default=0)
    n_moving = sum(ph == "moving" for *_, ph, _ in wins)
    print(f"  {TRAIN_WINDOW_SEC:g}초 구간 {len(wins)}개 -> {len(wins)}줄로 저장 예정"
          f" (잔잔 {len(wins) - n_moving}개, 출렁임 {n_moving}개)"
          f"  (구간끼리 차이: 흘수 최대 {spread_mm:.1f}mm, 기울기 최대 {spread_deg:.2f}°)")
    if input("  학습 데이터로 저장할까요? (Enter 저장 / n 버림): ").strip().lower() == "n":
        print("  버렸어요")
        return

    trial = datetime.now().isoformat(timespec="seconds")   # 같은 time = 같은 실험 (train_model.py가 이걸로 묶음)
    rows = []
    for i, f, n, ph, _ in wins:
        row = {"time": trial}
        row.update({k: round(v, 3) for k, v in f.items()})
        row.update({"zone": zone, "zone_no": ZONE_NUM[zone], "level": level, "weight_g": w_g,
                    "calc_ice_g": "" if calc_ice is None else round(calc_ice, 1),
                    "window": i, "n_samples": n, "phase": ph})
        rows.append(row)
    if not append_rows(TRAIN_FILE, rows, check_features=True):
        return
    # 0.1초 원본 (추 매단 순간부터 측정 끝까지, 흔들린 구간 포함) — 그래프·보고서용, 학습엔 안 씀
    raw = [{"trial": trial, "phase": "settle" if t < t0 else "measure", "t_s": round(t - t_hang, 2),
            **r, "zone": zone, "level": level, "weight_g": w_g}
           for t, r in since(t_hang, t1)]
    if raw:
        append_rows(RAW_FILE, raw)
    print(f"  {TRAIN_FILE}에 {len(rows)}줄 저장 (0.1초 원본 {len(raw)}개는 {RAW_FILE})")
    show_train_progress()
    print("  -> 추를 내리고, 다음 측정 전에 z(빈 배 기준)부터!")


# ===== 명령: 숫자 = 물리 계산 검증만 =====
def cmd_check(true_w):
    c = phys()
    if not c:
        print("  ! 물리 계산이 꺼져 있어요 (hull.stl 없음, 연습 모드, 또는 거리센서 고정값 모드)")
        return
    if not c.ref:
        print("  ! 먼저 빈 배 상태에서 z 로 기준을 잡으세요")
        return
    print(f"  [검증 실제 {true_w:g} g] 지금부터 {WINDOW_SEC:.0f}초 동안 측정합니다. 배를 건드리지 마세요.")
    t0 = time.time()
    gather(WINDOW_SEC, "검증")
    with calc_lock:
        c.finish("check", t0, true_w)


# ===== 명령: p 실시간 예측 =====
def cmd_predict_toggle():
    global model
    if model is not None:
        model = None
        print("  실시간 예측 끔")
        return
    if baseline is None:
        print("  ! 먼저 z로 빈 배 기준을 잡으세요 (예측도 빈 배 기준 변화량으로 해요)")
        return
    if not os.path.exists(MODEL_FILE):
        print(f"  ! {MODEL_FILE}이 없어요. 먼저:  python train_model.py {TRAIN_FILE}")
        return
    import joblib
    bundle = joblib.load(MODEL_FILE)
    src = bundle.get("data_file", "?")
    now_feats = features_from(mean_rec(recent(1) or [dict(baseline)]), baseline)
    missing = [c for c in bundle["features"] if c not in now_feats]
    if missing:
        print(f"  ! 이 모델({src}로 학습)은 지금 센서와 입력이 달라요: {', '.join(missing)} 없음\n"
              f"    python train_model.py {TRAIN_FILE} 로 다시 학습하세요")
        return
    if not FAKE and "fake" in src:
        print(f"  ! 주의: 이 모델은 연습 데이터({src})로 학습됐어요. 실제 배에는 {TRAIN_FILE}로 다시 학습하세요")
    if bool(FIXED_DIST) != ("fixed" in src):
        print(f"  ! 주의: 이 모델({src})은 거리센서 {'실측' if FIXED_DIST else '고정값'} 데이터로 학습됐는데 "
              f"지금은 {'고정값' if FIXED_DIST else '실측'} 모드예요. python train_model.py {TRAIN_FILE} 로 다시 학습하세요")
    model = bundle
    print(f"  실시간 예측 켬 (모델: {src}로 학습). 결과를 {PRINT_PRED_EVERY}초마다 보여줘요. 끄려면 p")


def predict_once():
    import pandas as pd
    recs = recent(PRED_WINDOW_SEC)
    if not recs or model is None:
        return None
    feats = features_from(mean_rec(recs), baseline)
    X = pd.DataFrame([[feats.get(c, np.nan) for c in model["features"]]], columns=model["features"])
    if X.isna().any(axis=None):
        report("pred", "예측 건너뜀: 값이 없는 센서가 있어요(-1)")
        return None
    zone = model["clf"].predict(X)[0]
    conf = float(model["clf"].predict_proba(X).max())
    grams = 0.0 if zone == "none" else max(0.0, float(model["reg"].predict(X)[0]))
    return ZONE_NUM.get(zone, 0), grams, conf


# ===== 1초마다: 물리 계산 + 예측 + InfluxDB·ThingSpeak 전송 (백그라운드) =====
def check_receiving():
    """연결은 됐는데 값이 안 들어오면 알려줌"""
    if FAKE or info["connected_at"] is None or time.time() - info["connected_at"] < 5:
        return
    with lock:
        last_t = samples[-1][0] if samples else 0.0
    if time.time() - last_t > 3:
        report("data", "ESP32 값이 3초 넘게 안 들어와요 (ESP32 전원·블루투스 연결 확인)")
    elif info["last_msg"].get("data", "").startswith("ESP32 값이"):
        report("data", "ESP32 값이 다시 들어와요")


def sender_loop():
    last_print = 0
    while running:
        time.sleep(SEND_EVERY_SEC)
        try:
            check_receiving()
            c = phys()
            phys_ice = None
            if c:                                              # 물리 계산 착빙량 (1초마다)
                with calc_lock:
                    line = c.update(int(time.time() * 1000))
                phys_ice = c.ice
                with lock:
                    if use_influx and line:
                        influx_buf.append(line)
                    if ts and phys_ice is not None:
                        ts.add({"ice_g": phys_ice})
            if model is not None:                              # 머신러닝 착빙 구역 예측
                pred = predict_once()
                if pred:
                    num, grams, conf = pred
                    with lock:
                        if use_influx:
                            influx_buf.append(f"icing,source=model zone={num:.1f},ice_g={grams:.1f},"
                                              f"confidence={conf:.3f} {int(time.time() * 1000)}")
                        if ts:
                            ts.add({"zone": num})
                            if phys_ice is None:               # 물리 계산이 없을 때만 홈페이지 착빙량을 ML 값으로
                                ts.add({"ice_g": grams})
                    if time.time() - last_print >= PRINT_PRED_EVERY:
                        last_print = time.time()
                        extra = f"  |  물리 계산 착빙량 {phys_ice:+.0f} g" if phys_ice is not None else ""
                        print(f"\n  [예측 {time.strftime('%H:%M:%S')}] {ZONE_KO[num]}  (확신도 {conf:.0%})"
                              f"  ML 착빙량 {grams:.0f} g{extra}")
            if use_influx:
                with lock:
                    lines = list(influx_buf)
                if lines:
                    try:
                        result = send_to_influx(lines)
                    except requests.RequestException as e:
                        result = f"InfluxDB 실패: 인터넷 연결 확인 ({e.__class__.__name__})"
                    with lock:
                        if "성공" in result:
                            del influx_buf[:len(lines)]
                        if len(influx_buf) > 3000:             # 계속 실패하면 오래된 값부터 버림
                            del influx_buf[:-3000]
                    report("influx", result)
            if ts:
                with lock:
                    ts.maybe_send()
                if ts.result:
                    report("thingspeak", ts.result)
                    ts.result = ""
        except Exception as e:                                 # 한 번 실패해도 전송은 계속
            report("sender", f"전송/계산 중 오류: {e.__class__.__name__}: {e}")


# ===== 명령: v 상태 보기 =====
def cmd_view():
    c = phys()
    print(f"  모드: {'연습(가짜 센서, 전송 안 함)' if FAKE else SERIAL_PORT}  |  "
          f"InfluxDB {'켜짐' if use_influx else '꺼짐'}  |  ThingSpeak {'켜짐' if ts else '꺼짐'}  |  "
          f"거리센서 {'고정값' if FIXED_DIST else '실측'}  |  "
          f"물리 계산 {'켜짐' if c else '꺼짐'}  |  머신러닝 영점 {'있음' if baseline else '없음'}  |  "
          f"예측 {'켜짐' if model else '꺼짐'}")
    for kind, msg in info["last_msg"].items():
        print(f"  최근 {kind}: {msg.splitlines()[0]}")
    if c:
        print(f"  물리 계산: {c.status()}")
    gather(3, "현재값")


# ===== 실행 =====
def main():
    global running, raw_file, raw_writer, calc
    # VS Code 실행 버튼 등 어디서 실행해도 hull.stl·csv 폴더·tare.json·train_data.csv를 이 파일이 있는 폴더 기준으로
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if "--selftest" in sys.argv:
        return selftest()
    if not FAKE:
        try:
            import serial
        except ImportError:
            raise SystemExit("pyserial이 없습니다:  python -m pip install pyserial")
        if not SERIAL_PORT:
            show_ports(serial)
            return
        if "--imu-zero" in sys.argv:
            return run_imu_zero()

    raw_file, raw_writer = open_raw_csv()
    if DROP_SENSORS:
        print(f"[거리센서 제외] {', '.join(DROP_SENSORS)} → 머신러닝·물리 계산·전송에서 뺌, 학습 데이터는 {TRAIN_FILE}")
    if FIXED_DIST:
        print("[거리센서 고정값 모드] " + "  ".join(f"{k} {v:g}" for k, v in FIXED_DIST.items())
              + " mm 로 고정 → 머신러닝은 자이로(roll, pitch)만 사용, 물리 계산 꺼짐"
              + f", 학습 데이터는 {TRAIN_FILE}")
    if FAKE:
        print("[연습 모드] 가짜 센서로 돌아갑니다. 인터넷 전송과 물리 계산은 꺼져 있어요.")
    elif not FIXED_DIST:                               # 고정값이면 흘수가 안 변해 물리 계산은 의미 없음
        calc = IceCalculator(STAMP)
    print(__doc__.split("[명령]")[1])
    print(f"InfluxDB 전송: {'켜짐' if use_influx else '꺼짐'}  /  ThingSpeak 전송: {'켜짐' if ts else '꺼짐'}"
          f"  /  물리 계산: {'켜짐' if phys() else '꺼짐'}")
    threading.Thread(target=reader_loop, daemon=True).start()
    threading.Thread(target=sender_loop, daemon=True).start()
    show_train_progress()
    commands = {"z": cmd_zero, "m": cmd_measure, "p": cmd_predict_toggle, "v": cmd_view}
    try:
        while True:
            cmd = input("\n명령 (z 빈 배 기준 / m 측정 / 숫자 검증 / p 예측 / v 보기 / q 종료): ").strip().lower()
            if cmd == "q":
                break
            if cmd in commands:
                commands[cmd]()
            elif cmd:
                try:
                    cmd_check(float(cmd))
                except ValueError:
                    print("  z, m, 숫자(예: 150), p, v, q 중에서 입력하세요")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        running = False
        if use_influx and influx_buf:                  # 남은 값 마저 보내기
            try:
                print("남은 값 전송:", send_to_influx(influx_buf))
            except requests.RequestException:
                pass
        raw_file.close()
        if calc:
            calc.close()
        print("\n종료")


# ===== 계산식 검증 (python bridge_ml.py --selftest) =====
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
    sensor_err = np.array([1.2, -0.8, 0.6, -1.5])[:len(NAMES)]   # 센서 높이를 잘못 잰 오차 [mm]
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

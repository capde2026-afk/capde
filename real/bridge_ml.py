"""
bridge_ml.py — bridge.py + 머신러닝
====================================
bridge.py가 하던 일(CSV 원본 저장, InfluxDB, ThingSpeak 전송)을 이 파일 하나로 하면서
  1) 학습 데이터 모으기 : 추를 매달고 정답을 입력하면 train_data.csv에 한 줄씩 저장
  2) 실시간 예측        : 학습된 모델로 착빙 구역·양을 예측해서
                          InfluxDB(Grafana)와 ThingSpeak(홈페이지 field7 zone, field8 ice_g)로 전송

- bridge.py 없이 혼자 실행됩니다. 포트·토큰 설정은 아래 '연결 설정' 칸에 있습니다.
- 이 파일에는 토큰(열쇠)이 들어가므로 GitHub에 올리지 마세요.
- COM 포트는 한 프로그램만 열 수 있으니, bridge.py를 같이 켜지 마세요.
- ESP32 코드는 그대로 두면 됩니다. (time_ms,d3,d4,d5,d6,roll,pitch 형식)

처음 한 번:  python -m pip install pyserial requests scikit-learn pandas joblib
실행:        python bridge_ml.py
연습:        python bridge_ml.py --fake   (ESP32 없이 가짜 센서, 인터넷 전송 안 함)

[명령]
  z : 빈 배 영점 잡기 (추를 다 뗀 상태. 측정·예측 전에 꼭!)
  m : 학습 데이터 측정 -> 정답 입력 -> 5초 평균 -> train_data.csv 저장
  p : 실시간 예측 켜기/끄기 (icing_model.joblib 필요)
  v : 지금 센서값과 전송 상태 보기
  q : 종료
"""
import csv
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
import requests

# ===== 연결 설정 (bridge.py에서 옮겨옴, 여기만 고치면 됩니다) =====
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


# ===== 머신러닝 설정 =====
ZERO_SEC = 3            # 영점 측정 시간 [초]
MEASURE_SEC = 5         # 학습 데이터 측정 시간 [초]
PRED_WINDOW_SEC = 2     # 예측할 때 최근 몇 초를 평균낼지
PRINT_PRED_EVERY = 3    # 예측 결과를 화면에 몇 초마다 보여줄지
MODEL_FILE = "icing_model.joblib"
FAKE = "--fake" in sys.argv
TRAIN_FILE = "train_data_fake.csv" if FAKE else "train_data.csv"   # 연습 데이터는 따로!

# 착빙 구역 번호 = 홈페이지 index.html의 CONFIG.ZONES 순서 (0 = 착빙 없음)
ZONES = {1: "stern_port", 2: "mid_port", 3: "bow_port",
         4: "stern_stbd", 5: "mid_stbd", 6: "bow_stbd", 0: "none"}
ZONE_KO = {0: "없음", 1: "선미 좌현", 2: "중앙 좌현", 3: "선수 좌현",
           4: "선미 우현", 5: "중앙 우현", 6: "선수 우현"}
ZONE_NUM = {name: n for n, name in ZONES.items()}
LEVELS = (1, 2, 3)

# ===== 프로그램 안에서 같이 쓰는 값 =====
lock = threading.Lock()
samples = deque(maxlen=6000)          # 최근 측정값 (받은 시각, {이름: 값}) 약 10분치
influx_buf = []                       # InfluxDB로 보낼 줄
info = {"columns": list(COLUMNS), "last_msg": {}, "received": 0}
baseline = None                       # 빈 배 영점 {이름: 값}
model = None                          # 예측용 모델 (p 명령으로 불러옴)
running = True
use_influx = (not FAKE) and bool(TOKEN) and not TOKEN.startswith("여기에")


# ===== 전송 도우미 (bridge.py에서 옮겨옴) =====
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
    """bridge.py의 ThingSpeak 전송 + 구역 번호는 평균 내지 않고 마지막 값으로 보냄"""
    def add(self, rec):
        if "zone" in rec:
            self.sums["zone"], self.counts["zone"] = float(rec["zone"]), 1
            rec = {k: v for k, v in rec.items() if k != "zone"}
        super().add(rec)


ts = None
if not FAKE and THINGSPEAK_WRITE_KEY and not THINGSPEAK_WRITE_KEY.startswith("여기에"):
    ts = TSSender()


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
        self.header_sent = False

    def set_scenario(self, zone, w_g, level):
        if zone == "none":
            self.state = (0.0, 0.0, 0.0, 0.0)
        else:
            cx, side = self.ZONE_XY[zone]
            self.state = (w_g / 1000, cx + self.rng.uniform(-0.07, 0.07),
                          side * self.rng.uniform(0.01, 0.055), self.HEIGHT[level])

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
        ds = [self.BASE[k] - (sink + sx * t_trim + sy * t_heel) * 1000 + n(0, 2.0)
              for k, (sx, sy) in self.SENSOR_XY.items()]
        roll = np.degrees(np.arctan(t_heel)) + 0.3 + n(0, 0.1)
        pitch = np.degrees(np.arctan(t_trim)) - 0.2 + n(0, 0.1)
        ms = int((time.time() - self.t0) * 1000)
        return f"{ms}," + ",".join(f"{d:.0f}" for d in ds) + f",{roll:.2f},{pitch:.2f}"


fake = FakeESP32() if FAKE else None


# ===== ESP32 값 받기 (백그라운드) =====
def open_raw_csv():
    os.makedirs(CSV_FOLDER, exist_ok=True)
    name = datetime.now().strftime(("fake_" if FAKE else "") + "data_%Y%m%d_%H%M%S.csv")
    path = os.path.join(CSV_FOLDER, name)
    f = open(path, "w", newline="", encoding="utf-8-sig")
    w = csv.writer(f)
    w.writerow(["pc_time"] + info["columns"])
    print(f"원본 CSV 저장 위치: {os.path.abspath(path)}")
    return f, w


raw_file = raw_writer = None     # main()에서 엶
last_flush = 0.0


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
    now = datetime.now()
    raw_writer.writerow([now.isoformat(timespec="milliseconds")] + text.split(","))
    if time.time() - last_flush > 1:                  # 1초마다 파일에 확실히 기록
        raw_file.flush()
        last_flush = time.time()
    line = to_line_protocol(rec, int(now.timestamp() * 1000))
    with lock:
        samples.append((time.time(), rec))
        info["received"] += 1
        if use_influx and line:
            influx_buf.append(line)
        if ts:
            ts.add(rec)


def reader_loop():
    if FAKE:
        while running:
            handle_line(fake.readline())
        return
    import serial
    while running:
        try:
            with serial.Serial(SERIAL_PORT, BAUD, timeout=1) as ser:
                report("serial", f"{SERIAL_PORT} 연결됨. ESP32 값을 받는 중")
                while running:
                    handle_line(ser.readline().decode("utf-8", errors="ignore").strip())
        except serial.SerialException as e:
            report("serial", f"{SERIAL_PORT} 연결 실패: {e}\n"
                             "  포트 번호, 블루투스 연결, 아두이노 시리얼 모니터가 꺼져 있는지 확인하세요. 3초마다 다시 시도합니다.")
            time.sleep(3)


# ===== 평균·영점·입력값 계산 =====
def recent(seconds):
    with lock:
        cut = time.time() - seconds
        return [r for t, r in samples if t >= cut]


def mean_rec(recs):
    """여러 측정값의 평균. 거리센서 -1(못 찾음)은 빼고 평균"""
    out = {}
    for k in recs[-1]:
        if k == "time_ms":
            continue
        vals = [r[k] for r in recs if k in r and not (is_dist(k) and r[k] < 0)]
        out[k] = float(np.mean(vals)) if vals else np.nan
    return out


def is_dist(name):
    return name.startswith("d") and name[1:].isdigit()


def features_from(avg, base):
    """영점 대비 변화량 = 모델 입력값"""
    f = {"roll_deg": avg["roll"] - base["roll"], "pitch_deg": avg["pitch"] - base["pitch"]}
    for k in avg:
        if is_dist(k):
            f[f"draft_{k}"] = base.get(k, np.nan) - avg[k]   # 수면까지 거리가 줄면 = 흘수 증가(+)
    return f


def gather(seconds, label):
    """지금부터 seconds초 동안 값을 모으면서 1초마다 진행 상황 출력"""
    t0 = time.time()
    for i in range(seconds):
        time.sleep(1)
        recs = recent(1)
        if recs:
            m = mean_rec(recs)
            ds = "  ".join(f"{k} {m[k]:.0f}" for k in m if is_dist(k))
            print(f"  {label} {i + 1}/{seconds}초  roll {m['roll']:+.2f}°  pitch {m['pitch']:+.2f}°  {ds} mm  ({len(recs)}개/초)")
        else:
            print(f"  {label} {i + 1}/{seconds}초  ! 값이 안 들어와요 (ESP32 전원·연결 확인)")
    with lock:
        return [r for t, r in samples if t >= t0]


def nan_names(d):
    return [k for k, v in d.items() if v is None or np.isnan(v)]


# ===== 명령: z 영점 =====
def cmd_zero():
    global baseline
    if fake:
        fake.set_scenario("none", 0, 0)
    input("추를 모두 떼고 물이 잔잔해지면 Enter")
    recs = gather(ZERO_SEC, "영점")
    if not recs:
        print("  ! 영점 실패: 값이 안 들어왔어요")
        return
    avg = mean_rec(recs)
    if nan_names(avg):
        print(f"  ! 이 센서 값이 없어요(-1): {', '.join(nan_names(avg))}. 연결 확인 후 다시 z")
        return
    baseline = avg
    print("  영점 완료")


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


def save_train_row(row):
    exists = os.path.exists(TRAIN_FILE)
    if exists:
        with open(TRAIN_FILE, encoding="utf-8") as f:
            header = next(csv.reader(f), None)
        if header and header != list(row):
            print(f"  ! {TRAIN_FILE}의 열이 지금 센서 구성과 달라요.\n"
                  f"    파일: {header}\n    지금: {list(row)}\n"
                  "    센서 구성이 바뀌었다면 파일 이름을 바꿔 두고 새로 모으세요.")
            return False
    while True:
        try:
            with open(TRAIN_FILE, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if not exists:
                    w.writeheader()
                w.writerow(row)
            return True
        except PermissionError:
            if input(f"  ! {TRAIN_FILE}이 엑셀에서 열려 있어요. 닫고 Enter (포기: n): ").strip() == "n":
                return False


def show_train_progress():
    if not os.path.exists(TRAIN_FILE):
        return
    with open(TRAIN_FILE, encoding="utf-8") as f:
        zones = [r["zone"] for r in csv.DictReader(f)]
    print(f"  {TRAIN_FILE} 지금까지 {len(zones)}줄: "
          + ", ".join(f"{ZONE_KO[n]} {zones.count(ZONES[n])}" for n in range(7)))


def cmd_measure():
    if baseline is None:
        print("  ! 먼저 z로 영점을 잡으세요")
        return
    label = ask_label()
    if label is None:
        return
    zone, w_g, level = label
    if fake:
        fake.set_scenario(zone, w_g, level)
    input("추를 매달고 물이 잔잔해지면 Enter" if zone != "none" else "그대로 Enter")
    recs = gather(MEASURE_SEC, "측정")
    if not recs:
        print("  ! 측정 실패: 값이 안 들어왔어요")
        return
    feats = features_from(mean_rec(recs), baseline)
    print("\n  결과(영점 대비): " + "  ".join(
        f"{k} {v:+.2f}" if "deg" in k else f"{k} {v:+.1f}mm" for k, v in feats.items()))
    if nan_names(feats):
        print(f"  ! {', '.join(nan_names(feats))} 값이 없어서 학습에 쓸 수 없어요. 센서 확인 후 다시 측정하세요")
        return
    if input("  저장할까요? (Enter 저장 / n 버림): ").strip().lower() == "n":
        print("  버렸어요")
        return
    row = {"time": datetime.now().isoformat(timespec="seconds")}
    row.update({k: round(v, 3) for k, v in feats.items()})
    row.update({"zone": zone, "zone_no": ZONE_NUM[zone], "level": level, "weight_g": w_g, "n_samples": len(recs)})
    if save_train_row(row):
        print(f"  {TRAIN_FILE}에 저장")
        show_train_progress()
        print("  -> 추를 떼고, 다음 측정 전에 z(영점)부터!")


# ===== 명령: p 실시간 예측 =====
def cmd_predict_toggle():
    global model
    if model is not None:
        model = None
        print("  실시간 예측 끔")
        return
    if baseline is None:
        print("  ! 먼저 z로 영점을 잡으세요 (예측도 빈 배 기준 변화량으로 해요)")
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
        print(f"  ! 주의: 이 모델은 연습 데이터({src})로 학습됐어요. 실제 배에는 train_data.csv로 다시 학습하세요")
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


# ===== 1초마다: 예측 + InfluxDB·ThingSpeak 전송 (백그라운드) =====
def sender_loop():
    last_print = 0
    while running:
        time.sleep(SEND_EVERY_SEC)
        if model is not None:
            pred = predict_once()
            if pred:
                num, grams, conf = pred
                with lock:
                    if use_influx:
                        influx_buf.append(f"icing,source=model zone={num:.1f},ice_g={grams:.1f},"
                                          f"confidence={conf:.3f} {int(time.time() * 1000)}")
                    if ts:
                        ts.add({"zone": num, "ice_g": grams})
                if time.time() - last_print >= PRINT_PRED_EVERY:
                    last_print = time.time()
                    print(f"\n  [예측 {time.strftime('%H:%M:%S')}] {ZONE_KO[num]}  {grams:.0f} g  (확신도 {conf:.0%})")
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
                    if len(influx_buf) > 3000:
                        del influx_buf[:-3000]
                report("influx", result)
        if ts:
            with lock:
                ts.maybe_send()
            if ts.result:
                report("thingspeak", ts.result)
                ts.result = ""


# ===== 명령: v 상태 보기 =====
def cmd_view():
    print(f"  모드: {'연습(가짜 센서, 전송 안 함)' if FAKE else SERIAL_PORT}  |  "
          f"InfluxDB {'켜짐' if use_influx else '꺼짐'}  |  ThingSpeak {'켜짐' if ts else '꺼짐'}  |  "
          f"영점 {'있음' if baseline else '없음'}  |  예측 {'켜짐' if model else '꺼짐'}")
    for kind, msg in info["last_msg"].items():
        print(f"  최근 {kind}: {msg.splitlines()[0]}")
    gather(3, "현재값")


# ===== 메인 =====
def main():
    global running, raw_file, raw_writer
    if not FAKE and not SERIAL_PORT:
        import serial
        show_ports(serial)
        return
    raw_file, raw_writer = open_raw_csv()
    print(__doc__.split("[명령]")[1])
    print(f"InfluxDB 전송: {'켜짐' if use_influx else '꺼짐'}  /  ThingSpeak 전송: {'켜짐' if ts else '꺼짐'}")
    threading.Thread(target=reader_loop, daemon=True).start()
    threading.Thread(target=sender_loop, daemon=True).start()
    show_train_progress()
    commands = {"z": cmd_zero, "m": cmd_measure, "p": cmd_predict_toggle, "v": cmd_view}
    try:
        while True:
            cmd = input("\n명령 (z 영점 / m 측정 / p 예측 / v 보기 / q 종료): ").strip().lower()
            if cmd == "q":
                break
            if cmd in commands:
                commands[cmd]()
            elif cmd:
                print("  z, m, p, v, q 중에서 입력하세요")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        running = False
        if use_influx and influx_buf:
            try:
                print("남은 값 전송:", send_to_influx(influx_buf))
            except requests.RequestException:
                pass
        raw_file.close()
        print("\n종료")


if __name__ == "__main__":
    main()

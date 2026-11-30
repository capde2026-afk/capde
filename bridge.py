# bridge.py
# ESP32가 보내는 센서 값을 노트북에서 받아서
#   1) CSV 파일로 저장하고
#   2) InfluxDB로 보내 Grafana에서 자세히 보이게 하고 (0.1초 간격)
#   3) ThingSpeak로 보내 홈페이지 안에서도 움직이게 하는 '다리' 코드 (16초 평균)
#
# ESP32가 보내는 한 줄: time_ms,d3,d4,d5,d6,roll,pitch
#   (거리 mm, 각도 °, 센서를 못 찾으면 -1)
#
# 처음 한 번:  py -m pip install pyserial requests
# 실행:        py bridge.py
# 멈추기:      Ctrl + C
#
# 이 파일에는 토큰(열쇠)이 들어가므로 GitHub에 올리지 마세요.

import csv
import os
import threading
import time
from datetime import datetime

import requests

# ===== 설정 (여기만 고치면 됩니다) =====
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


# ===== 실행 =====
def main():
    import serial

    if not SERIAL_PORT:
        show_ports(serial)
        return

    use_influx = bool(TOKEN) and not TOKEN.startswith("여기에")
    if not use_influx:
        print("TOKEN이 없어 InfluxDB 전송은 건너뛰고 CSV만 저장합니다.")
    ts = ThingSpeakSender() if THINGSPEAK_WRITE_KEY and not THINGSPEAK_WRITE_KEY.startswith("여기에") else None
    print("홈페이지(ThingSpeak) 전송:", f"켜짐, {TS_EVERY_SEC}초마다 평균값" if ts else "꺼짐 (THINGSPEAK_WRITE_KEY 없음)")

    columns = list(COLUMNS)
    os.makedirs(CSV_FOLDER, exist_ok=True)
    csv_path = os.path.join(CSV_FOLDER, datetime.now().strftime("data_%Y%m%d_%H%M%S.csv"))
    f = open(csv_path, "w", newline="", encoding="utf-8-sig")   # 엑셀에서 한글 안 깨지게
    writer = csv.writer(f)
    writer.writerow(["pc_time"] + columns)
    print(f"CSV 저장 위치: {os.path.abspath(csv_path)}")

    buffer, received, last_rec = [], 0, None
    last_report = time.time()
    warned_mismatch = False

    try:
        while True:
            try:
                with serial.Serial(SERIAL_PORT, BAUD, timeout=1) as ser:
                    print(f"{SERIAL_PORT} 연결됨. ESP32 값을 기다리는 중...")
                    while True:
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
                                if text[0].isdigit() and text.count(",") and not warned_mismatch:
                                    print("값 개수가 COLUMNS와 다릅니다. ESP32 코드의 출력 순서에 맞게 COLUMNS를 고치세요:", text)
                                    warned_mismatch = True
                                elif not text[0].isdigit():
                                    print("ESP32:", text)              # 'Sensor 3 OK' 같은 안내 문구
                                continue
                            now = datetime.now()
                            writer.writerow([now.isoformat(timespec="milliseconds")] + text.split(","))
                            line = to_line_protocol(rec, int(now.timestamp() * 1000))
                            if line:
                                buffer.append(line)
                            received += 1
                            last_rec = rec
                            if ts:
                                ts.add(rec)

                        if time.time() - last_report >= SEND_EVERY_SEC:
                            last_report = time.time()
                            f.flush()
                            if received == 0:
                                print(time.strftime("%H:%M:%S"), "받은 값 없음 (ESP32 전원과 연결을 확인하세요)")
                                continue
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
                            print(time.strftime("%H:%M:%S"), f"{received}줄 받음", result, "|", short(last_rec))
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


if __name__ == "__main__":
    main()

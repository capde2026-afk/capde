"""
착빙 감지 모델 학습 (scikit-learn) — 거리센서 4개(d3~d6) + 자이로 버전
=====================================================================
bridge_ml.py(newnewbridge)에서 m 명령으로 모은 train_data.csv 를 읽어서 모델 2개를 학습합니다.
  1) 분류 모델: 어느 구역에 착빙됐나?  (zone: none, stern_port ... bow_stbd)
  2) 회귀 모델: 몇 g 착빙됐나?        (weight_g, 추를 매단 줄만으로 학습)
결과는 icing_model.joblib 로 저장 -> bridge_ml.py 에서 p 를 누르면 불러와서 실시간 예측

처음 한 번:  python -m pip install pandas scikit-learn joblib
실행:        python train_model.py                       (같은 폴더의 train_data.csv)
연습:        python train_model.py train_data_fake.csv   (bridge_ml.py --fake 로 모은 연습 데이터)

- 이 파일은 bridge_ml.py 와 같은 폴더에 두세요 (train_data.csv, icing_model.joblib 도 그 폴더).
- 입력(X)은 파일에서 자동으로 고릅니다: roll_deg, pitch_deg, draft_로 시작하는 열(지금은 draft_d3~d6)
  -> 센서 구성이 바뀌어도 이 파일은 고칠 필요 없습니다. (bridge 쪽 데이터만 새로 모으면 됨)
- bridge_ml.py 를 켜 둔 채로 다른 창에서 돌려도 됩니다 (COM 포트를 안 씀).
  학습이 끝나면 bridge 에서 p 를 눌러 새 모델을 불러오세요 (예측이 켜져 있었다면 p 두 번: 끄고 다시 켜기).
- m 한 번(실험 1번)이 2초 구간 여러 줄로 저장됩니다. time 이 같은 줄 = 같은 실험.
  실력 검사 때 같은 실험의 줄이 '공부'와 '시험'에 나뉘어 들어가면 답을 미리 본 셈이라 정확도가 부풀려지므로,
  검사는 항상 실험 단위로 나눕니다 (처음 보는 실험을 맞히는 실력).
"""
import os
import sys
from datetime import datetime

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict

try:                                           # scikit-learn 1.0 이상
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:
    StratifiedGroupKFold = None

pd.set_option("display.width", 200)        # 표가 잘리지 않게
pd.set_option("display.max_columns", None)

# ── 설정 ───────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "train_data.csv")
if not os.path.exists(DATA_FILE) and os.path.exists(os.path.join(HERE, os.path.basename(DATA_FILE))):
    DATA_FILE = os.path.join(HERE, os.path.basename(DATA_FILE))   # 다른 폴더에서 실행해도 찾게
MODEL_FILE = os.path.join(HERE, "icing_model.joblib")
N_TREES = 300            # 랜덤포레스트 나무 개수 (많을수록 안정적, 조금 느려짐)

# 구역 이름 (bridge_ml.py 의 ZONES 와 같은 이름, 홈페이지 순서)
ZONE_KO = {"none": "없음", "stern_port": "선미 좌현", "mid_port": "중앙 좌현", "bow_port": "선수 좌현",
           "stern_stbd": "선미 우현", "mid_stbd": "중앙 우현", "bow_stbd": "선수 우현"}
ko = lambda z: ZONE_KO.get(z, z)


def read_csv(path):
    """엑셀에서 열었다 저장하면 인코딩이 바뀔 수 있어서 두 가지로 시도"""
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"{path} 을 읽지 못했어요 (인코딩 문제). 엑셀에서 'CSV UTF-8'로 다시 저장해 보세요.")


# ── 1. 데이터 불러오기 ─────────────────────────────────────────
if not os.path.exists(DATA_FILE):
    raise SystemExit(f"{DATA_FILE} 이 없어요.\n"
                     "bridge_ml.py 를 실행해서 z(빈 배 기준) -> 추 매달기 -> m(측정·정답 입력)으로 먼저 모으세요.")
df = read_csv(DATA_FILE)

# 입력(X): 모델이 '보는' 값 = 빈 배 기준 대비 변화량 / 출력(y): 모델이 '맞혀야 할' 정답
FEATURES = [c for c in df.columns if c in ("roll_deg", "pitch_deg") or c.startswith("draft_")]
missing = [c for c in ("zone", "weight_g") if c not in df.columns]
if missing or not FEATURES:
    raise SystemExit(f"{os.path.basename(DATA_FILE)} 에 필요한 열이 없어요: {missing or '입력 열(roll_deg, draft_..)'}\n"
                     f"  지금 열: {list(df.columns)}\n  bridge_ml.py 의 m 명령으로 만든 파일인지 확인하세요.")

n_all = len(df)
df = df.dropna(subset=FEATURES + ["zone", "weight_g"]).reset_index(drop=True)
X = df[FEATURES]
y_zone = df["zone"].astype(str)
# 실험 번호: time 이 같은 줄 = 한 번의 m (time 이 없거나 빈 줄은 한 줄씩 따로)
if "time" in df.columns:
    groups = df["time"].astype(str).where(df["time"].notna(), "row" + df.index.astype(str))
else:
    groups = pd.Series("row" + df.index.astype(str), index=df.index)
trials = groups.groupby(y_zone).nunique()           # 구역별 실험 횟수
counts = y_zone.value_counts()                       # 구역별 줄 수
n_trials = groups.nunique()

print(f"데이터: {os.path.basename(DATA_FILE)}  실험 {n_trials}번, {len(df)}줄"
      + (f" (빈칸 있는 {n_all - len(df)}줄 제외)" if n_all > len(df) else ""))
print(f"입력 {len(FEATURES)}개: {', '.join(FEATURES)}")
print("구역별 실험 횟수(줄 수): " + ", ".join(f"{ko(z)} {trials.get(z, 0)}({counts.get(z, 0)})" for z in ZONE_KO)
      + "".join(f", {z} {trials[z]}({counts[z]})" for z in counts.index if z not in ZONE_KO))
iced = df[y_zone != "none"]
g_iced = groups[iced.index]
if len(iced):
    print(f"추 무게 범위: {iced['weight_g'].min():g} ~ {iced['weight_g'].max():g} g"
          "  (이 범위 밖 무게는 머신러닝이 잘 못 맞혀요)")
if "fake" in os.path.basename(DATA_FILE):
    print("※ 연습(가짜 센서) 데이터입니다. 실제 배에는 train_data.csv 로 다시 학습하세요.")

if counts.size < 2:
    raise SystemExit("\n구역이 한 가지뿐이라 학습할 수 없어요. 여러 구역에 추를 매달아 더 모으세요.")
if "none" not in counts:
    print("! 추 없는(구역 0) 실험이 없어요. 몇 번 해 두면 '착빙 없음'도 맞힐 수 있어요.")
few = [ko(z) for z in list(ZONE_KO) + sorted(set(trials.index) - set(ZONE_KO)) if z in trials and trials[z] < 5]
if few:
    print(f"! 실험이 5번보다 적은 구역: {', '.join(few)} — 구역마다 위치·무게·단수를 바꿔 5번 이상 하면 믿을 만해져요.")

# ── 2. 분류 모델 실력 확인: 착빙 구역 ─────────────────────────────
#   교차검증: 실험들을 k묶음으로 나눠, 각 묶음을 '그 실험을 한 번도 안 본 모델'로 맞혀 봄
#   (같은 실험의 2초 구간들은 항상 같은 묶음 -> 처음 보는 실험을 맞히는 진짜 실력)
print("\n=== [분류] 착빙 구역 ===")
k = int(min(5, trials.min()))
if k >= 2:
    if StratifiedGroupKFold is not None:
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
    else:
        cv = GroupKFold(n_splits=k)
    z_pred = cross_val_predict(RandomForestClassifier(n_estimators=N_TREES, random_state=42), X, y_zone,
                               groups=groups, cv=cv)
    print(f"정확도: {accuracy_score(y_zone, z_pred):.1%}  ({k}-겹 교차검증, 학습에 안 쓴 실험으로 맞힌 비율)")
    order = [ko(z) for z in list(ZONE_KO) + sorted(set(counts.index) - set(ZONE_KO)) if z in counts.index]
    tab = pd.crosstab(y_zone.map(ko), pd.Series(z_pred).map(ko), rownames=["실제"], colnames=["예측"])
    print("\n헷갈림 표 (행: 실제, 열: 예측, 대각선 = 맞힘, 단위: 줄)")
    print(tab.reindex(index=order, columns=order, fill_value=0))
else:
    print("어떤 구역이 실험 1번뿐이라 정확도 검사는 건너뜀 (구역마다 2번 이상 필요)")

# ── 3. 회귀 모델 실력 확인: 착빙량(g) ────────────────────────────
#   추를 매단 줄로만 학습 (예측할 때도 구역이 '없음'이 아닐 때만 무게를 씀)
print("\n=== [회귀] 착빙량 ===")
n_iced_trials = g_iced.nunique()
if n_iced_trials >= 5:
    Xi, yi = iced[FEATURES], iced["weight_g"]
    w_pred = cross_val_predict(RandomForestRegressor(n_estimators=N_TREES, random_state=42), Xi, yi,
                               groups=g_iced, cv=GroupKFold(n_splits=min(5, n_iced_trials)))
    print(f"머신러닝 평균 오차(MAE): {mean_absolute_error(yi, w_pred):.1f} g   "
          f"R² {r2_score(yi, w_pred):.3f} (1에 가까울수록 좋음)   [실험 {n_iced_trials}번]")
else:
    print(f"추를 매단 실험이 {n_iced_trials}번뿐이라 오차 검사는 건너뜀 (5번 이상 필요)")

# 물리 계산(hull.stl)과 비교: m 으로 측정할 때 같은 구간으로 계산한 값이 calc_ice_g 에 저장됨 (실험마다 1개)
if "calc_ice_g" in df.columns:
    phys = iced.assign(g=g_iced, calc=pd.to_numeric(iced["calc_ice_g"], errors="coerce"))
    phys = phys[phys["calc"].notna()].drop_duplicates("g")
    if len(phys):
        err = phys["calc"] - phys["weight_g"]
        print(f"물리 계산 평균 오차(MAE):  {err.abs().mean():.1f} g   (평균 {err.mean():+.1f} g 치우침)   [실험 {len(phys)}번]")

print(f"\n홈페이지용: 학습 데이터 {n_trials}개 실험 케이스, 총 {len(df)}개 샘플")

# ── 4. 최종 모델은 전체 데이터로 학습해서 저장 ──────────────────
clf = RandomForestClassifier(n_estimators=N_TREES, random_state=42).fit(X, y_zone)
reg = RandomForestRegressor(n_estimators=N_TREES, random_state=42).fit(iced[FEATURES], iced["weight_g"])

print("\n=== 센서별 중요도 (구역 분류 기준) ===")
imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
for name, v in imp.items():
    print(f"{name:12s} {'#' * int(v * 50)} {v:.2f}")

joblib.dump({"clf": clf, "reg": reg, "features": FEATURES,
             "data_file": os.path.basename(DATA_FILE), "n_rows": len(df), "n_trials": n_trials,
             "trained_at": datetime.now().isoformat(timespec="seconds")}, MODEL_FILE)
print(f"\n{MODEL_FILE} 저장 완료")
print("-> bridge_ml.py 에서 z(빈 배 기준) 후 p 를 누르면 실시간 예측이 켜집니다.")

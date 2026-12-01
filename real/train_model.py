"""
착빙 감지 모델 학습 (scikit-learn)
---------------------------------
icing_data.csv 를 읽어서 모델 2개를 학습합니다.
  1) 분류 모델: 어느 구역에 착빙됐나?  (zone)
  2) 회귀 모델: 총 몇 g 착빙됐나?      (weight_g)

실행:  python train_model.py   ->  icing_model.joblib 생성
"""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

pd.set_option("display.width", 200)        # 표가 잘리지 않게
pd.set_option("display.max_columns", None)

# ── 1. 데이터 불러오기 ─────────────────────────────────────────
df = pd.read_csv("icing_data.csv")
print(f"데이터 {len(df)}줄 불러옴\n")

# 입력(X): 모델이 '보는' 센서값 / 출력(y): 모델이 '맞혀야 할' 정답
FEATURES = [
    "roll_deg", "pitch_deg",
    "draft_bow_p", "draft_bow_s",
    "draft_mid_p", "draft_mid_s",
    "draft_stern_p", "draft_stern_s",
]
X = df[FEATURES]
y_zone = df["zone"]
y_weight = df["weight_g"]

# ── 2. 공부용(80%) / 시험용(20%) 나누기 ───────────────────────────
#   시험용 데이터는 학습 때 절대 안 보여줌 -> '처음 보는 문제'로 실력 확인
X_tr, X_te, z_tr, z_te, w_tr, w_te = train_test_split(
    X, y_zone, y_weight, test_size=0.2, random_state=42, stratify=y_zone
)

# ── 3. 분류 모델: 착빙 구역 맞히기 ──────────────────────────────
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_tr, z_tr)                       # <- 이 한 줄이 '학습'
z_pred = clf.predict(X_te)                # <- 시험 보기

print("=== [분류] 착빙 구역 ===")
print(f"시험 정확도: {accuracy_score(z_te, z_pred):.1%}")

# 어떤 구역을 어떤 구역으로 헷갈렸는지 표 (대각선 = 정답)
print("\n헷갈림 표 (행: 실제, 열: 예측)")
print(pd.crosstab(z_te, z_pred, rownames=["실제"], colnames=["예측"]))

# 데이터를 5번 다르게 나눠 평균 -> 운 좋게 잘 나온 건지 확인
cv = cross_val_score(RandomForestClassifier(n_estimators=200, random_state=42), X, y_zone, cv=5)
print(f"\n5-겹 교차검증 정확도: {cv.mean():.1%} (±{cv.std():.1%})")

# ── 4. 회귀 모델: 착빙량(g) 맞히기 ──────────────────────────────
reg = RandomForestRegressor(n_estimators=200, random_state=42)
reg.fit(X_tr, w_tr)
w_pred = reg.predict(X_te)

print("\n=== [회귀] 착빙량 ===")
print(f"평균 오차(MAE): {mean_absolute_error(w_te, w_pred):.1f} g")
print(f"R² 점수: {r2_score(w_te, w_pred):.3f}  (1에 가까울수록 좋음)")

# ── 5. 어떤 센서가 판단에 중요했나 ─────────────────────────────
print("\n=== 센서별 중요도 (구역 분류 기준) ===")
imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
for name, v in imp.items():
    print(f"{name:15s} {'#' * int(v * 100)} {v:.2f}")

# ── 6. 최종 모델은 전체 데이터로 다시 학습해서 저장 ──────────────
clf.fit(X, y_zone)
reg.fit(X, y_weight)
joblib.dump({"clf": clf, "reg": reg, "features": FEATURES}, "icing_model.joblib")
print("\nicing_model.joblib 저장 완료 (라즈베리파이로 옮겨서 predict.py로 사용)")

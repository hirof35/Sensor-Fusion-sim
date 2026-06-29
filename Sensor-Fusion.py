import numpy as np
import matplotlib.pyplot as plt

# 毎回同じノイズの再現性を確保
np.random.seed(42)

# ==========================================
# 1. パラメータ設定 (シミュレーターのスライダーに相当)
# ==========================================
dt = 0.1             # タイムステップ (秒)
N = 100              # 全ステップ数 (10秒分)
t = np.arange(0, N * dt, dt)

# センサーの特性（ここを書き換えて実験できます）
gps_noise_std = 3.0  # GPSのノイズの大きさ
imu_bias = 0.2       # IMUの定常的なズレ（バイアス/ドリフトの原因）
imu_noise_std = 0.1  # IMUの純粋なノイズ

# ==========================================
# 2. 真の軌道とセンサーデータの生成
# ==========================================
# オブジェクトは「常に速度 2.0 m/s」で真っ直ぐ進むと仮定
true_v = 2.0
true_x = true_v * t

# --- GPSデータの生成 ---
# 真の位置に、平均0・標準偏差 gps_noise_std のバラつきを加える
measured_gps = true_x + np.random.normal(0, gps_noise_std, N)

# --- IMUデータの生成 ---
# 加速度計の想定。真の加速度(0)にバイアスとノイズが乗る
measured_acc = 0.0 + imu_bias + np.random.normal(0, imu_noise_std, N)

# 比較用：IMU（加速度）だけを単純に2回積分した結果（デッドレコニング）
imu_only_x = np.zeros(N)
v_estimate = 0.0  # 初期速度
for i in range(1, N):
    # 速度を積分: v = v + a*dt
    v_estimate += measured_acc[i-1] * dt
    # 位置を積分: x = x + v*dt
    imu_only_x[i] = imu_only_x[i-1] + v_estimate * dt

# ==========================================
# 3. カルマンフィルターによるマトリックス初期化
# ==========================================
# 状態ベクトル X = [[位置], [速度]]
X = np.array([[0.0],  # 初期位置
              [2.0]]) # 初期速度

# 状態遷移行列 A (物理法則：位置 = 前の位置 + 速度*dt)
A = np.array([[1.0,  dt],
              [0.0, 1.0]])

# 制御入力行列 B (IMUの加速度が位置と速度にどう影響するか)
B = np.array([[0.5 * (dt**2)],
              [dt]])

# 観測行列 H (GPSは「位置」だけを教えてくれるので、速度の要素は0にする)
H = np.array([[1.0, 0.0]])

# 共分散行列 P (自分の推定がどれくらい不確かか。最初は大きめに設定)
P = np.array([[10.0,  0.0],
              [ 0.0, 10.0]])

# プロセスノイズ共分散 Q (IMUの予測モデルをどれくらい「疑うか」)
q_std = 0.05
Q = np.array([[0.25*(dt**4), 0.5*(dt**3)],
              [0.5*(dt**3),   dt**2]]) * (q_std**2)

# 観測ノイズ共分散 R (GPSの測定誤差。実際のノイズの分散を入れる)
R = np.array([[gps_noise_std**2]])

# ==========================================
# 4. カルマンフィルター ループ（センサーフュージョン）
# ==========================================
kf_x = np.zeros(N)

for i in range(N):
    # 【1. 予測ステップ (Predict)】
    # IMUの加速度(u)を使って、次の瞬間の「位置」と「速度」を大雑把に予測する
    u = measured_acc[i]
    X = A @ X + B * u
    P = A @ P @ A.T + Q

    # 【2. 更新ステップ (Update)】
    # GPSの測定値(Z)を取り込み、予測のズレを修正する
    Z = np.array([[measured_gps[i]]])
    y = Z - H @ X                       # 残差（実際のGPS値 - 事前予測した位置）
    S = H @ P @ H.T + R                 # 予測とGPSを合わせた全体のバラつき
    
    # カルマンゲイン K の計算（GPSとIMU、どちらを何割信じるかの黄金比）
    K = P @ H.T @ np.linalg.inv(S)
    
    # 状態の補正（予測値に、ゲインを掛けた残差を足す）
    X = X + K @ y
    # 不確実さの更新
    I = np.eye(2)
    P = (I - K @ H) @ P

    # フュージョンした結果の「位置」を保存
    kf_x[i] = X[0, 0]

# ==========================================
# 5. グラフで視覚化
# ==========================================
plt.figure(figsize=(12, 6))
plt.plot(t, true_x, 'k-', label='True Position (真の実値)', linewidth=2.5)
plt.scatter(t, measured_gps, color='red', alpha=0.5, label='GPS Only (ノイズ大・全体的には正確)', s=20)
plt.plot(t, imu_only_x, 'g--', label='IMU Only (滑らかだが時間とともにドリフト)')
plt.plot(t, kf_x, 'b-', label='Kalman Filter Fusion (統合後の理想的な軌跡)', linewidth=2)

plt.title('Sensor Fusion: IMU (Drift) + GPS (Noise)')
plt.xlabel('Time (seconds)')
plt.ylabel('Position (meters)')
plt.legend()
plt.grid(True)
plt.show()

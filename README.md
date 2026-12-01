# INDI drone

Bộ điều khiển tốc độ góc INDI (Incremental Nonlinear Dynamic Inversion) cho PX4, kiểm chứng trên PX4 SITL + Gazebo
Harmonic: so sánh INDI với PID, rồi drone mang tay máy gắp vật (ROS 2). Mô phỏng dùng khung **F450** của drone thật
(mục 3). Bản port lên PX4 v1.17 dùng cho drone thật F450 + Pixhawk 6C (mục 5).

| Thư mục | Nội dung |
|---|---|
| `indi_sim/` | SITL không cần ROS: model F450 (`config/f450.yaml`), kịch bản bay INDI vs PID, nhiễu, F450 có tay máy, world Gazebo, phân tích ULog, tham số drone thật |
| `aerial_manip_ws/` | ROS 2 workspace của tay máy: `aerial_manip_sim` (bridge offboard, mission, launch), `arm_description`, `arm_hw`, `arm_perception`, `px4_msgs` |
| `px4_patches/main/` | Code INDI trên PX4 `main` (nhánh `feature/indi-rate-control`, dùng cho SITL) |
| `px4_patches/v1.17/` | Bản port INDI lên PX4 v1.17.0, target `px4_fmu-v6c_indi` (Pixhawk 6C) |
| `gz_harmonic_ws/src/` | `ros_gz`, `gz_ros2_control` nhánh `humble` (submodule, không sửa) |
| `tools/export_px4_patches.sh` | Xuất lại `px4_patches/` sau khi commit trong PX4 |

## 1. Yêu cầu

- Ubuntu 22.04, ROS 2 Humble (`/opt/ros/humble`), Gazebo Harmonic (gz-sim 8, kèm gói dev).
- **Clone vào đúng `~/INDI_drone`**: `indi_sim/env/harmonic.sh` dùng đường dẫn `$HOME/INDI_drone`.
- Không cài `ros-humble-ros-gz` / `ros-humble-gz-ros2-control` từ apt (bản cho Gazebo Fortress); dùng overlay ở bước 2.4.

## 2. Cài đặt (một lần)

### 2.1 Clone

```bash
git clone --recursive git@github.com:luongduy0703/indi_drone.git ~/INDI_drone
cd ~/INDI_drone
```

### 2.2 PX4 có INDI (từ patch)

PX4 không nằm trong repo này. Mỗi thư mục `px4_patches/*/` có file `BASE` ghi commit PX4 gốc và tên nhánh; patch
được áp lên đó bằng `git am` (cần `git config --global user.name/user.email`). Hai cây PX4 là worktree của cùng một
clone `~/PX4-Autopilot`.

```bash
cd ~/INDI_drone
git clone https://github.com/PX4/PX4-Autopilot.git ~/PX4-Autopilot
bash ~/PX4-Autopilot/Tools/setup/ubuntu.sh            # toolchain PX4 (một lần, sau đó đăng xuất / đăng nhập lại)

# SITL: PX4 main + INDI
. px4_patches/main/BASE
git -C ~/PX4-Autopilot worktree add -b "$branch" ~/INDI_drone/PX4-Autopilot "$base"
git -C PX4-Autopilot am "$PWD"/px4_patches/main/*.patch
git -C PX4-Autopilot submodule update --init --recursive

# Pixhawk 6C: PX4 v1.17.0 + INDI (chỉ cần nếu build firmware cho drone thật)
. px4_patches/v1.17/BASE
git -C ~/PX4-Autopilot fetch --tags
git -C ~/PX4-Autopilot worktree add -b "$branch" ~/INDI_drone/PX4-Autopilot-v1.17 "$base"
git -C PX4-Autopilot-v1.17 am "$PWD"/px4_patches/v1.17/*.patch
git -C PX4-Autopilot-v1.17 submodule update --init --recursive
```

### 2.3 Build PX4 SITL và kiểm tra

```bash
cd ~/INDI_drone/PX4-Autopilot
make px4_sitl_default                       # firmware SITL + tham số MC_INDI_*
make tests TESTFILTER=rate_control          # unit test RateControl + IndiRateControl
```

### 2.4 Gazebo overlay, plugin nhiễu, uXRCE-DDS agent, Python

```bash
~/INDI_drone/indi_sim/env/build_overlay.sh  # build ros_gz + gz_ros2_control cho Harmonic vào gz_harmonic_ws/install

cd ~/INDI_drone/indi_sim/gz/plugins && mkdir -p build && cd build && cmake .. && make   # plugin IndiDisturbance

python3 -m pip install --user mavsdk pyulog numpy scipy matplotlib pyyaml opencv-python onnxruntime pytest
```

Micro XRCE-DDS Agent (`MicroXRCEAgent`, cầu nối PX4 ↔ ROS 2) build từ source theo hướng dẫn PX4:
<https://docs.px4.io/main/en/middleware/uxrce_dds.html#install-standalone-from-source>.

### 2.5 ROS 2 workspace của tay máy

```bash
source ~/INDI_drone/indi_sim/env/harmonic.sh
cd ~/INDI_drone/aerial_manip_ws && colcon build --symlink-install
```

Trọng số nhận dạng vật (`objects4_v1_*.onnx`) không có trong git: chép vào
`aerial_manip_ws/src/arm_perception/weights/` và kiểm tra bằng `sha256sum -c SHA256SUMS`
(xem `aerial_manip_ws/src/arm_perception/README.md`). Chỉ cần cho `mode:=pipeline`.

## 3. Khung mô phỏng: F450

Model Gazebo dựng theo drone thật: quad X, motor cách tâm 0.20 m, SunnySky X2212 KV980, cánh 1045, pin 3S;
1.51 kg không tay máy, 2.07 kg có tay máy (hover ở throttle ≈ 0.60, như drone thật).

- `indi_sim/config/f450.yaml` là nguồn duy nhất của số liệu khung. Sau khi sửa, sinh lại model:
  `python3 indi_sim/gz/f450/make_f450.py` (ghi `indi_sim/gz/models/f450*`, in khối lượng / quán tính / lực đẩy
  để cập nhật airframe).
- Giá trị **giả định**, cần đo trên drone thật: chân đáp (skid cách tâm ±0.125 m, đáy thấp hơn thân 0.19 m),
  phân bố khối lượng, hằng số thời gian motor (0.04 / 0.06 s).
- Model F450 nằm trong `indi_sim/gz/models`, không nằm trong PX4. Vì vậy các script của indi_sim tự khởi động
  Gazebo trước rồi mới chạy PX4; không dùng `make px4_sitl gz_f450` trực tiếp.

| Airframe SITL | Dùng cho |
|---|---|
| `4026_gz_f450` | F450 không tay máy (mục 4.1) |
| `4022_gz_f450_arm` | F450 + tay máy, optical flow + cảm biến khoảng cách, không GNSS (như drone thật) |
| `4023_gz_f450_arm_gps` | như 4022 nhưng dùng GNSS |
| `4024_gz_f450_arm_ev` | như 4022 nhưng dùng external vision (motion capture giả lập) |
| `4025_gz_f450_arm_ev_pidtuned` | 4024 + gain PID autotune. **Gain hiện vẫn lấy từ x500, cần autotune lại trên F450** |

Phase 4–7 chạy trên x500. Log và báo cáo của các phase đó giữ nguyên, nhưng script hiện tại dùng hằng số F450.

## 4. Chạy mô phỏng

Mọi kịch bản giữ độ cao ≤ 2 m (bay trong nhà, trần 3 m). `MC_RATE_MODE`: `0` = PID, `1` = INDI.

### 4.1 INDI vs PID trên F450 (không cần ROS)

```bash
cd ~/INDI_drone/indi_sim

# Terminal 1: SITL + Gazebo GUI + pxh shell
./launch_gui.sh 1                                    # 1 = INDI; tham số 2: world (mặc định default)

# Terminal 2: kịch bản trên SITL đang chạy
python3 scenarios.py hover   --mode 1 --attach       # cất cánh 2 m, hover 20 s, hạ cánh
python3 scenarios.py switch  --modes 0 1 0 1 --attach    # đổi PID/INDI khi đang hover
python3 scenarios.py doublet --mode 1 --attach --altitude 1.5
```

Trong pxh shell: `param set MC_RATE_MODE 1` (đổi bộ điều khiển khi đang bay), `listener indi_status`.

Chạy tự động, mỗi kịch bản khởi động lại SITL sạch:

```bash
./run_phase4.sh --repeats 3                          # hover / switch / doublet, PID và INDI
python3 phase5.py pulse --mode 1 [--gui]             # nhiễu: pulse, manip_low/high, payload, wind, takeoff
./run_phase5.sh --repeats 3
python3 analyze_flight.py logs/<log>.ulg             # PNG + metrics, kết quả vào results/
```

Bản port v1.17 cũng chạy được trên SITL (đã có airframe 4026):
`PX4_DIR=~/INDI_drone/PX4-Autopilot-v1.17 python3 scenarios.py hover --mode 1`.

### 4.2 F450 có tay máy, không ROS mission

```bash
source ~/INDI_drone/indi_sim/env/harmonic.sh         # mỗi terminal mới, một lần
cd ~/INDI_drone/indi_sim
python3 f450_arm_sitl.py hover --mode 1 --airframe 4023   # hover 1.3 m rồi dừng
python3 f450_arm_sitl.py sweep --mode 1 --airframe 4023   # tay máy home → duỗi → home khi đang hover
python3 f450_arm_sitl.py cycle --mode 1 --airframe 4023   # cất / hạ cánh trên giá đỡ
python3 f450_arm_sitl.py start --gui                 # chỉ khởi động; dừng: python3 f450_arm_sitl.py stop
```

Model `f450_arm` được sinh tự động từ `arm_description` (`gz/f450_arm/make_f450_arm.py`) khi chạy lần đầu.
Các chuyến bay này (MAVSDK) chờ có global position. Airframe mặc định 4022 (flow) không có global position, nên ở
đây dùng `--airframe 4023` (GNSS). Muốn bay với 4022 thì dùng hệ ROS ở mục 4.3.

### 4.3 Toàn bộ hệ thống ROS 2: bay và gắp vật

Một lệnh launch khởi động PX4 SITL, Gazebo, ros_gz bridge, `MicroXRCEAgent` và các node của `aerial_manip_sim`:

```bash
# Terminal 1
source ~/INDI_drone/indi_sim/env/harmonic.sh
ros2 launch aerial_manip_sim sim.launch.py mode:=script rate_mode:=1 nav:=ev

# Terminal 2
source ~/INDI_drone/indi_sim/env/harmonic.sh
ros2 run aerial_manip_sim mission script --scenario reach_slow    # cất cánh, chạy kịch bản tay máy, hạ cánh
```

`nav`: `flow` (mặc định, airframe 4022, như drone thật), `gps` (4023) hoặc `ev` (4024, motion capture giả lập).
Với `flow`, việc cất cánh và chạy kịch bản vẫn bình thường, nhưng **hạ cánh lên giá đỡ không thành công**: nhiễu ước
lượng vị trí ngang lớn hơn dung sai căn chỉnh 2 cm. Drone thật cần precision landing bằng marker. Muốn chạy trọn
chu trình trên giá đỡ trong sim thì dùng `nav:=ev`.

Gắp và đặt vật trên bàn (world `indi_pick_place`, cần trọng số ở bước 2.5):

```bash
ros2 launch aerial_manip_sim sim.launch.py mode:=pipeline         # terminal 1
ros2 run aerial_manip_sim mission pick                            # terminal 2
```

Thử failsafe: `mission dropout` (mất offboard), `mission homing_fail`, `mission refuse --indi`.
Tham số launch (`gui`, `nav`, `world`, `perception`, …): `ros2 launch aerial_manip_sim sim.launch.py --show-args`.

## 5. Firmware cho drone thật (Pixhawk 6C)

> **Chưa sẵn sàng bay tự do.** Tham số INDI của drone thật là giá trị ước lượng, chỉ dành cho thử nghiệm có
> dây buộc. `MC_RATE_MODE` vẫn là 0 (PID).

```bash
cd ~/INDI_drone/PX4-Autopilot-v1.17
make px4_fmu-v6c_indi                       # build/px4_fmu-v6c_indi/px4_fmu-v6c_indi.px4
make px4_fmu-v6c_indi upload                # nạp qua USB (hoặc dùng QGroundControl)
```

Tham số ban đầu cho F450: QGroundControl → Parameters → Tools → Load from file →
`indi_sim/config/hw_f450_indi_initial.params`.

Các tham số chỉ dành cho SITL, **không bật trên drone thật** (`sim_fake_gcs_heartbeat`, `sim_test_services`):
xem mục "Safety" trong `aerial_manip_ws/README.md`.

## 6. Tài liệu chi tiết

- `indi_sim/README.md`: khung F450, mọi kịch bản, chiến dịch A/B, nhiễu Phase 5, bảng tham số `MC_INDI_*`, sao lưu log.
- `aerial_manip_ws/README.md`: topic / service, landing, đồng bộ `px4_msgs` với PX4.
- `aerial_manip_ws/src/*/README.md`: mô tả tay máy, firmware ESP32, perception.

## 7. Cập nhật repo

```bash
cd ~/INDI_drone
tools/export_px4_patches.sh                 # chỉ khi đã commit thay đổi trong PX4-Autopilot*
git add -A && git commit -m "..." && git push
```

Báo cáo và ghi chú (`*.md` khác `README.md`), ULog, rosbag và thư mục build không được đưa lên git.

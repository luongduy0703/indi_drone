# indi_sim: INDI vs PID trên PX4 SITL + Gazebo (gz_f450)

Khung mặc định là **F450 của drone thật** (từ 2026-12-01; Phase 4–7 chạy trên x500, log / kết quả cũ giữ nguyên).
- `config/f450.yaml`: một nguồn duy nhất cho khung (khối lượng thành phần, vị trí motor 0.20 m, motor X2212 KV980 +
  cánh 1045, chân đáp **giả định**). Sửa xong thì chạy `python3 gz/f450/make_f450.py` (sinh `gz/models/f450_base`,
  `f450`, `f450_wind`, `f450_base_wind`, `f450_payload`, có trong git; in báo cáo khối lượng / quán tính / lực đẩy).
- Airframe PX4: `4026_gz_f450` (drone trần), `4022`–`4025_gz_f450_arm*` (có tay máy; model `gz/models/f450_arm` sinh
  bởi `gz/f450_arm/make_f450_arm.py`, không nằm trong git).
- Model F450 nằm trong indi_sim, không trong PX4: script luôn tự khởi động Gazebo trước rồi mới chạy PX4
  (`sitl.py`, `launch_gui.sh`), vì PX4 tự khởi động Gazebo thì chỉ spawn từ thư mục model của nó.

Firmware: `~/INDI_drone/PX4-Autopilot` (git worktree, branch `feature/indi-rate-control`).
Mọi kịch bản giữ độ cao ≤ 2 m (bay trong nhà, trần 3 m); script tự hạ cánh nếu vượt 2.5 m hoặc nghiêng > 45°.

## Build và cài đặt

```bash
cd ~/INDI_drone/PX4-Autopilot && make px4_sitl_default     # build SITL (firmware + mc_indi_params.yaml)
make tests TESTFILTER=rate_control                           # unit test RateControl + IndiRateControl (19 test INDI)
python3 -m pip install --user mavsdk-grpc pyulog matplotlib numpy

# plugin nhiễu Gazebo (Phase 5), cần gz-sim8 dev (Gazebo Harmonic)
cd ~/INDI_drone/indi_sim/gz/plugins && mkdir -p build && cd build && cmake .. && make
```

Python bindings của gz-msgs10 (gói Ubuntu) không load được với protobuf 7 (MAVSDK): `disturbance.py` tự đặt
`PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` trước khi import.

## Chạy tay, có Gazebo GUI

Terminal 1: SITL + GUI + pxh shell (`MC_RATE_MODE` được đặt lúc boot):

```bash
cd ~/INDI_drone/indi_sim
./launch_gui.sh 1            # 0 = PID, 1 = INDI; tham số thứ 2: world (mặc định default)
```

Terminal 2: chạy kịch bản trên SITL đang mở (`--attach`):

```bash
python3 scenarios.py hover   --mode 1 --attach          # arm -> takeoff 2 m -> hover 20 s -> land
python3 scenarios.py switch  --modes 0 1 0 1 --attach   # đổi mode khi hover, cách nhau 10 s
python3 scenarios.py doublet --mode 1 --attach --altitude 1.5   # doublet roll ±5° (offboard attitude, PD độ cao)
python3 scenarios.py doublet --mode 1 --attach --altitude 1.5 --axis yaw --amplitude 30   # doublet yaw ±30°
```

Trong pxh shell cũng có thể đổi mode trực tiếp khi đang bay: `param set MC_RATE_MODE 1`,
và xem trạng thái: `listener indi_status`.

## Chạy tự động (SITL khởi động lại sạch cho mỗi kịch bản)

```bash
./run_phase4.sh                  # headless, mỗi kịch bản 1 lần
./run_phase4.sh --repeats 3      # mỗi kịch bản 3 lần -> results/phase4_summary.md (mean ± std)
./run_phase4.sh --gui            # có Gazebo GUI
```

ULog được copy vào `logs/p4_r<lần>_<kịch bản>_<ngày>_<giờ>.ulg` (`pid_hover`, `indi_hover`, `switch_0101`,
`pid_doublet`, `indi_doublet`, `pid_yaw_doublet`, `indi_yaw_doublet`). `config/logger_topics.txt` bật log full rate (250 Hz) cho
`indi_status`, `actuator_motors`, `sensor_gyro`, attitude/rate và setpoint.

## Sao lưu `logs/`

ULog (`logs/**/*.ulg`), rosbag (`logs/bags/`, `*.db3`) và ảnh probe **bị gitignore**: git chỉ giữ các file nhỏ
(`*.arm.json`, `*.npz`, `*.out`, ...) và `results/`. Mất `logs/` là mất dữ liệu gốc của mọi bảng trong `results/`
(đã xảy ra trước 2026-11-16: toàn bộ ULog Phase 4–7 mất, không khôi phục được; chỉ còn file được git track).
Sao lưu ra ngoài máy sau mỗi đợt bay (vài trăm MB / đợt):

```bash
# ổ ngoài (đường dẫn ví dụ): copy thêm, không xoá gì ở đích
rsync -a --info=progress2 ~/INDI_drone/indi_sim/logs/ /media/$USER/<ổ>/indi_sim_logs/
# kho của lab qua ssh (máy / thư mục do lab cấp)
rsync -a --info=progress2 ~/INDI_drone/indi_sim/logs/ <user>@<máy-lab>:<thư-mục>/indi_sim_logs/
# kiểm tra: không còn file nào khác (in ra danh sách file thiếu / khác ở đích)
rsync -a --dry-run --checksum --itemize-changes ~/INDI_drone/indi_sim/logs/ /media/$USER/<ổ>/indi_sim_logs/
# khôi phục
rsync -a /media/$USER/<ổ>/indi_sim_logs/ ~/INDI_drone/indi_sim/logs/
```

- Không dùng `--delete` khi sao lưu: file xoá nhầm ở máy sẽ bị xoá luôn ở bản sao.
- Ghi tên đợt bay và commit indi_sim / PX4 tương ứng vào `results/` (đã có trong các báo cáo), để log tìm lại được.
- `PX4-Autopilot/build/px4_sitl_default/rootfs/log/` cũng có bản gốc của ULog SITL, nhưng bị xoá khi build lại
  sạch: không phải bản sao lưu.

## Phân tích

```bash
python3 analyze_flight.py logs/pid_hover_*.ulg logs/indi_hover_*.ulg   # PNG + metrics.json + bảng so sánh
python3 measure_delay.py logs/indi_doublet_*.ulg                       # trễ actuator -> gia tốc góc (hằng số model F450)
python3 identify_actuator.py logs/<log>.ulg [--window T0 T1]           # mọi khung, param từ log: ACT_DLY, TAU_M/MD, hiệu suất
python3 identify_actuator.py logs/<log>.ulg --inject-delay-ms 8        # kiểm tra script: phải ra trễ gốc + 8 ms
python3 identify_actuator.py logs/<log>.ulg --fix-delay-ms 6           # trễ đo riêng trên bàn: chỉ fit TAU_M/MD
python3 scenarios.py chirp --mode 0       # kích thích cho identify_actuator: quét rate log 1->15 Hz, roll rồi pitch
python3 scenarios.py autotune --mode 0    # kích thích của PX4 mc_autotune (MC_AT_APPLY 0), script tự lấy các pha
```

- `results/<log>_overview.png`: attitude và rate (setpoint vs thực), 4 motor, độ cao.
  Nền xanh = INDI đang điều khiển, gạch chéo = `landed_hold`, nét đứt = chuyển mode.
- `results/<log>_indi.png`: ν vs ω̇_f, τ_cmd vs τ_f (N·m), τn_cmd vs τn_f (chấm đỏ = `delta_limited`).
  INDI chạy nền cả khi PID đang điều khiển (để chuyển mode bumpless), nên các đường này có ở cả hai mode.
- `results/<log>_delay.png/json`: fit trễ truyền d (số mẫu 4 ms) và hằng số thời gian motor (roll/pitch),
  fit yaw: hiệu suất drag và quán tính rotor I_r (G2). d = 0 là giả định của mô hình motor trong INDI.
- `results/phase4_summary.md`: `summarize_phase4.py`, mean ± std theo kịch bản, takeoff hold theo từng lần bay.

## A/B tham số (trước Phase 5)

```bash
./run_ab.sh ir36 --param MC_INDI_IR=0.0000036              # 3x INDI hover + doublet roll + doublet yaw
./run_ab.sh k25 --param MC_INDI_KR=25 --param MC_INDI_KP=25
./run_rate_ab.sh                                            # 3x doublet rate roll ±45°/s: PID, INDI K20, K25
python3 compare_ab.py base='logs/p4_r*_indi' ir36='logs/ab_ir36_r*_indi'   # bảng mean ± std
python3 measure_delay.py logs/<log>.ulg --yaw-delay 1 --tau-up 0.051 --tau-down 0.074   # log F450 (log x500 p4_*: dùng bản trước 2026-12-01)
```

`scenarios.py rate_doublet`: offboard rate setpoint 0 → +45 → −45°/s (mỗi bước 0.3 s), đo overshoot / rise
time của vòng rate (`analyze_flight.rate_step_metrics`).

## Phase 5: nhiễu (PID vs INDI, hover 1.5 m, Hold)

Gazebo được indi_sim tự khởi động (`sitl.start_sitl_custom`) với `gz/server.config` (bản sao server.config của
PX4 + `IndiDisturbance` + WindEffects k = 0.15), world / model gốc của PX4 không bị sửa:

| chương trình | world / model | nội dung |
|---|---|---|
| `pulse` | default / f450 | xung 0.2 s: roll 1 / 1.75 / 2.5 N·m, yaw 0.2 / 0.4 / 0.6 N·m, lực Bắc 10 / 20 / 30 N |
| `manip_low`, `manip_high` | default / f450 | torque roll rồi pitch 0.29 / 0.74 N·m (0.3 kg × 10 cm / 0.5 kg × 15 cm): step 5 s, ramp 2 s + giữ 3 s, sine 0.5 Hz (8 s), 1 Hz (6 s) |
| `payload` | default / `gz/models/f450_payload` | 0.3 kg gắn cứng tại (+10, 0, −5) cm, hover 20 s |
| `wind` | `gz/worlds/indi_windy.sdf` / `gz/models/f450_wind` | gió Bắc 3 m/s, giật 7 m/s (2 lần), giật ngang (3, 5) m/s, về 0 |
| `probe_roll`, `probe_yaw`, `probe_force` | default / f450 | tăng dần biên độ xung, chọn mức lớn nhất PID còn giữ được |
| `takeoff`, `takeoff_payload` | default / f450, f450_payload | chỉ cất cánh, hover 8 s, hạ cánh (sweep ngưỡng nhả takeoff hold) |

```bash
python3 phase5.py pulse --mode 1                       # 1 chuyến (0 = PID, 1 = INDI), thêm --gui để xem
python3 phase5.py manip_high --mode 0 --param MC_INDI_JXX=0.0167
./run_phase5.sh --repeats 3                            # chiến dịch đầu (p5, a–f, xem đầu file), ~2 giờ
./run_phase5.sh --prefix p5b                           # chiến dịch p5b (DTN_MAX 1.0, yaw cố định, a–g), ~3 giờ
./run_phase5.sh --repeats 3 --only b                   # chỉ manipulator
./run_phase5.sh --prefix p5b --only g                  # chỉ sweep ngưỡng nhả takeoff hold
python3 analyze_disturbance.py logs/p5_*_r*_*.ulg      # results/phase5_summary.md, <log>_disturbance.json
python3 plot_compare.py logs/p5_*_r*_*.ulg             # results/p5_<chương trình>_compare.png, _events.png/.csv
python3 analyze_disturbance.py logs/p5b_*_r*_*.ulg --prefix p5b --out phase5b_summary
python3 plot_compare.py logs/p5b_*_r*_*.ulg --prefix p5b   # results/p5b_*.png
```

Nhiễu tay trên SITL đang chạy: `gz topic -t /indi_sim/disturbance -m gz.msgs.StringMsg -p
'data: "type=pulse id=x tx=1.0 ty=0 tz=0 fn=0 fe=0 fd=0 duration=0.2"'` (torque body FRD [N·m], lực world NED [N];
`type=ramp ... ramp=2 hold=3`, `type=sine ... freq=1 duration=6`, `type=clear`). Thời điểm bắt đầu / kết thúc
(sim time = thời gian ULog) được publish trên `/indi_sim/disturbance/events` và lưu vào `logs/<ulog>.events.json`.

Yaw setpoint: `phase5.py` gửi reposition (MAVSDK `goto_location`) tại vị trí hiện tại với heading hiện tại ngay
sau khi cất cánh. Ở Hold, yaw của triplet là NaN và `FlightTaskAuto` (MPC_YAW_MODE 0) quay yaw setpoint về phía
waypoint mỗi khi nhiễu đẩy drone ra khỏi bán kính chấp nhận; yaw cố định của triplet tắt cơ chế này. Cột
"yaw sp moved" trong bảng vẫn kiểm tra (> 1°).

Chỉ số mỗi event (`analyze_disturbance.py`, mean ± std theo các lần chạy): lệch attitude lớn nhất (setpoint vs
thực), thời gian phục hồi về ±0.5° (step/ramp: "on" trong lúc nhiễu, "off" sau khi bỏ nhiễu), lệch vị trí lớn
nhất (ground truth, so với trung bình 1 s trước), RMS attitude error trong lúc nhiễu, số mẫu `delta_limited`,
tỉ lệ motor bão hòa, fault.

## Tham số INDI (`MC_INDI_*`, `src/modules/mc_rate_control/mc_indi_params.yaml`)

| tham số | default | ý nghĩa | cách tune |
|---|---|---|---|
| `MC_RATE_MODE` | 0 | 0 PID, 1 INDI; đổi được khi bay (bumpless) | fault → PID đến khi disarm |
| `MC_INDI_KR`, `KP` | 25 1/s | ν = K (ω_sp − ω): 1/hằng số thời gian vòng rate roll/pitch | tăng đến khi overshoot bước rate ~10 % hoặc motor rung; giảm nếu `delta_limited` thường xuyên khi bay bình thường |
| `MC_INDI_KY` | 12 1/s | như trên cho yaw | yaw bị giới hạn bởi drag torque nhỏ, tăng ít |
| `MC_INDI_JXX`, `JYY`, `JZZ` | 0.0239 / 0.0239 / 0.044 kg·m² | quán tính dùng trong Δτ = J(ν − ω̇_f) | lấy từ CAD / thử con lắc. J thấp → phản ứng chậm hơn, J cao → overshoot (test: dao động từ ~2× trở lên) |
| `MC_INDI_FCUT` | 25 Hz | Butterworth bậc 2 cho ω̇ và τ_f (đồng bộ) | thấp: ít nhiễu, trễ hơn; < nửa tần số vòng rate |
| `MC_INDI_FCUT_Y` | 12 Hz | cutoff riêng cho yaw (0 = FCUT) | tune theo nhiễu gyro thật: yaw khuếch đại nhiễu J_zz·ω̇/M_yaw |
| `MC_INDI_TAU_M`, `TAU_MD` | 16 / 32 ms | mô hình motor bậc 1 (lên / xuống) cho τ_f | fit từ log (`measure_delay.py`); sai lệch làm mất đồng bộ τ_f với ω̇_f |
| `MC_INDI_KF`, `KM` | 8.55e-6, 0.016 m | thrust = KF ω², drag torque = KM · thrust | từ datasheet / bench test; KM quyết định hiệu suất yaw |
| `MC_INDI_IR` | 3.6e-6 kg·m² | quán tính rotor, số hạng G2 (phản lực khi tăng/giảm tốc rotor), chiếm phần lớn hiệu suất yaw tần số cao | 0 tắt; tune bằng A/B rung yaw / doublet yaw, fit (`measure_delay.py`) nhận dạng kém |
| `MC_INDI_WMIN`, `WMAX` | 150 / 1000 rad/s | map tuyến tính lệnh motor → tốc độ rotor | theo ESC / motor thật |
| `MC_INDI_RPM_FB` | 0 | dùng rpm đo được (esc_status) thay mô hình motor | 0 trong SITL (gz_bridge publish tốc độ lệnh) |
| `MC_INDI_DTN_MAX` | 1.0 | giới hạn Δτ chuẩn hóa mỗi bước so với τn_f (đã lọc); **chặn lỗi số** (gyro / rpm glitch), không phải để định hình đáp ứng | không được hoạt động khi bay bình thường kể cả nhiễu lớn; 0.25 (default cũ) làm chậm bão hòa motor ~80 ms, xung roll 2.5 N·m 57° thay vì 32°. Định hình đáp ứng bằng KR/KP/KY |
| `MC_INDI_TO_DZ`, `TO_VZ`, `TO_TMO` | 0.15 m, 0.3 m/s, 5 s | giữ landed hold (không tích lũy) đến khi lên 0.15 m / 0.3 m/s / timeout | TO_TMO phải dài hơn thời gian spool up trên mặt đất. Hạ xuống 0.08 m / 0.1 m/s không giảm lệch pitch lúc cất cánh với payload lệch tâm (lệch có sẵn trước liftoff) và nhả hold trước liftoff 27 ms do nhiễu vz: giữ default (PHASE5_REPORT mục 2.4) |

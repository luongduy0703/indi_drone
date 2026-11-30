# INDI drone

Bộ điều khiển tốc độ góc INDI cho PX4, mô phỏng SITL + Gazebo Harmonic và tay máy gắp trên drone.

| Thư mục | Nội dung |
|---|---|
| `indi_sim/` | Kịch bản SITL, world/model Gazebo, script phân tích log, tham số drone thật (`hw_f450`) |
| `aerial_manip_ws/` | ROS 2 workspace cho tay máy (mô tả, phần cứng, perception, tác vụ gắp) |
| `px4_patches/main/` | Các commit INDI trên PX4 `main` (nhánh `feature/indi-rate-control`) |
| `px4_patches/v1.17/` | Bản port INDI lên PX4 v1.17.0 cho Pixhawk 6C (nhánh `feature/indi-rate-control-v1.17`) |
| `gz_harmonic_ws/src/` | `ros_gz`, `gz_ros2_control` nhánh `humble` (submodule, không sửa) |
| `tools/` | `export_px4_patches.sh` |

## Clone

```bash
git clone --recursive git@github.com:luongduy0703/indi_drone.git INDI_drone
```

## Dựng lại PX4 có INDI

Mỗi thư mục trong `px4_patches/` có file `BASE` ghi commit PX4 gốc (`base`) và nhánh (`branch`).

```bash
cd INDI_drone
git clone https://github.com/PX4/PX4-Autopilot.git ~/PX4-Autopilot

# PX4 main + INDI
. px4_patches/main/BASE
git -C ~/PX4-Autopilot worktree add -b "$branch" "$PWD/PX4-Autopilot" "$base"
git -C PX4-Autopilot am px4_patches/main/*.patch
git -C PX4-Autopilot submodule update --init --recursive

# PX4 v1.17.0 + INDI (Pixhawk 6C)
. px4_patches/v1.17/BASE
git -C ~/PX4-Autopilot fetch --tags
git -C ~/PX4-Autopilot worktree add -b "$branch" "$PWD/PX4-Autopilot-v1.17" "$base"
git -C PX4-Autopilot-v1.17 am px4_patches/v1.17/*.patch
git -C PX4-Autopilot-v1.17 submodule update --init --recursive
```

## Cập nhật

PX4 là repo riêng và không được push. Sau khi commit trong `PX4-Autopilot*`, xuất lại patch rồi commit ở đây:

```bash
tools/export_px4_patches.sh
git add -A && git commit -m "..." && git push
```

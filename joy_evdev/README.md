# joy_evdev

ROS2 Python joystick driver using the **evdev** interface.  
Works without the kernel `joydev` module (`CONFIG_INPUT_JOYDEV`), which is
useful on boards (e.g. RK3588 vendor kernels) where that module was stripped.

## How it works

```
/dev/input/eventX  ──evdev──>  joy_node  ──/joy──>  teleop_twist_joy  ──/cmd_vel──>  base
```

`joy_node` reads raw HID events (`EV_ABS` / `EV_KEY`) from the evdev device,
normalises axes to `[-1, 1]` with a deadzone, and publishes
`sensor_msgs/Joy` on `/joy` — exactly like the standard `joy` package.

## Install on the robot

```bash
# 1. python evdev dependency
sudo apt install python3-evdev

# 2. put this package in your workspace
cd ~/ros2_ws/src
# (copy/clone joy_evdev here)

# 3. build & source
cd ~/ros2_ws
colcon build --packages-select joy_evdev
source install/setup.bash
```

## Run

### Just the joystick
```bash
ros2 launch joy_evdev joy.launch.py
# or explicit device:
ros2 launch joy_evdev joy.launch.py device:=/dev/input/by-id/usb-DragonRise_Inc._Generic_USB_Joystick-event-joystick
```

At startup it prints the axis/button mapping, e.g.:
```
--- axes (6) ---
  axis[0] = ABS_X
  axis[1] = ABS_Y
  ...
--- buttons (12) ---
  button[0] = BTN_SOUTH
  ...
```
Note these indices — you'll need them for teleop config.

### Joystick + teleop (drive the base)
```bash
# install teleop_twist_joy once
sudo apt install ros-humble-teleop-twist-joy

ros2 launch joy_evdev teleop_joy.launch.py
```

Edit `axis_linear`, `axis_angular`, `enable_button` in
`launch/teleop_joy.launch.py` to match the mapping printed by joy_node.

### Verify
```bash
ros2 topic echo /joy        # axes/buttons update as you move the pad
ros2 topic echo /cmd_vel    # linear.x / angular.z while holding deadman
```

## Parameters

| param | default | meaning |
|-------|---------|---------|
| `device` | `''` (auto) | evdev device path. Empty = autodetect |
| `deadzone` | `0.05` | axis deadzone, fraction of full range |
| `autorepeat_rate` | `0.0` | Hz to republish when idle. 0 = off |

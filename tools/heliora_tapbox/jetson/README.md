# Heliora Jetson deserializer bring-up

This directory holds the Tegra234 device-tree overlays and the V4L2 capture
config for the TI FPD-Link deserializer boards.

## Driver

JetPack L4T does not ship `ds90ub960`. Port `drivers/media/i2c/ds90ub960.c`
from mainline Linux 6.6+ (compatible strings `ti,ds90ub960-q1` and
`ti,ds90ub9702-q1`) and enable `CONFIG_VIDEO_DS90UB960`.

## Overlay

```bash
dtc -@ -I dts -O dtb -o /boot/tegra234-heliora-ds90ub9702.dtbo \
    tools/heliora_tapbox/jetson/tegra234-heliora-ds90ub9702.dts
```

If the used-repeater test finds a DS90UB953 serializer, use
`tegra234-heliora-ds90ub960.dts` instead.

Confirm the camera I2C bus on the carrier (`i2cdetect -y -r 2` is typical on
the Orin Nano / NX devkit after the CAM_I2C mux). The deserializer should
appear at `0x3d` with the usual EVM straps.

## Capture

```bash
# CI / laptop (no hardware)
python3 -m tools.heliora_tapbox.jetson_capture --mode mock --ticks 5

# Live V4L2 after the overlay and driver are loaded
python3 -m tools.heliora_tapbox.jetson_capture --mode v4l2 --tap-mode in_car_rx_only
```

In-car mode keeps backchannel TX and I2C pass-through disabled. Bench mode
(`--tap-mode bench_host`) is only for a loose used camera on a current-limited
16 V supply.

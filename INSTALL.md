# Install Heliora on a comma four

This guide is for the owner of the 2026 Tesla Model Y. You do not need to be a developer. Keep the car parked, the comma powered, and yourself able to watch the comma screen.

Heliora is a fork of openpilot. One command over SSH installs it. Your current software is kept as a backup.

## What you need

- A comma four already running openpilot or sunnypilot, on AGNOS 20.8 or 20.8-sunnypilot.1, mounted in the Model Y
- The comma four powered (car on, or comma powered from USB) and on Wi-Fi
- A laptop or phone that can join the same Wi-Fi as the comma, or a USB-C tether from the comma to a computer
- About 15 minutes, plus a reboot

You will use these software branches:

| Branch | What it is | When to use it |
|---|---|---|
| `heliora/v6-release` | Installable Heliora for this Model Y | Normal install |
| `device` | comma's openpilot v1.0.1 plus the Model Y fingerprint fix | Known-good fallback. Never edit this branch |

If SSH already works, go straight to step 3.

## 1. Turn on SSH on the comma four

1. On the comma screen, open **Settings**.
2. Open **Developer**.
3. Turn **SSH** on.
4. Tap **SSH Keys**.
5. Enter your GitHub username (the name, not the email). The comma downloads the public keys from that GitHub account.

If you have never made an SSH key on your computer:

**macOS or Linux terminal**

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519
```

Press Enter to accept the defaults. Then copy the public key:

```bash
cat ~/.ssh/id_ed25519.pub
```

**Windows PowerShell**

```powershell
ssh-keygen -t ed25519 -f $env:USERPROFILE\.ssh\id_ed25519
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
```

Add that public key to GitHub: GitHub → Settings → SSH and GPG keys → New SSH key. Then enter the same GitHub username on the comma.

## 2. Connect to the comma

Find the comma's IP address:

- USB tether: usually `192.168.43.1`
- Same Wi-Fi: shown under Settings → Network

From your computer:

```bash
ssh comma@192.168.43.1
```

Replace the address if yours is different. The username is `comma`. If asked whether you trust the host, type `yes`.

You should see a prompt on the comma. Leave this SSH window open.

## 3. Install

On the comma (in the SSH window), run this one command:

```bash
curl -fsSL https://raw.githubusercontent.com/i-am-penguin/Heliora-public/heliora/v6-release/scripts/install/heliora_install.sh | bash
```

The installer will:

1. Download the branch into `/data/openpilot.heliora`, next to your current software
2. Check it on your comma: no missing files, every library loads, every process can start, and a camera buffer can be allocated
3. Stop there, with nothing changed, if any check fails
4. Move the current `/data/openpilot` aside as a backup
5. Put Heliora in `/data/openpilot`
6. Set safe default params (updates off, km/h on, UAE display on) and turn every optional Heliora feature off, even if an earlier install left it on
7. Reboot

It never updates or reflashes AGNOS when the comma runs 20.8 or a rebuild of it such as 20.8-sunnypilot.1.

If you already accepted openpilot's or sunnypilot's terms and finished the training guide on this comma, nothing else is needed. If not, the comma's screen asks for them after the reboot, and the comma stays offroad until they are done.

To see what would happen without changing anything, end the command with `| bash -s -- --dry-run`. To install another branch, end it with `| bash -s -- --branch NAME`.

## 4. What success looks like

After the reboot:

- The comma screen comes back to the normal openpilot home screen
- SSH still works
- This command prints `HEALTHCHECK PASS`:

```bash
ssh comma@192.168.43.1 "bash /data/heliora_deploy/heliora_healthcheck.sh"
```

With the car on, it also prints `onroad: True`. If the comma stays offroad with the car on, it prints the reason.

### Check the cameras while parked

Do this once before the first drive. Sit in the driver's seat with the car in Park, and run:

```bash
ssh comma@192.168.43.1 "bash /data/heliora_deploy/heliora_healthcheck.sh --parked"
```

Then press the brake so that the car is ready to drive, and stay in Park. In about a minute it prints PASS or FAIL for the onroad start, each of the three cameras, both driving models, the panda and the processes. It changes nothing. Lines that start with NOT WORKING say which features can't act on your car, and why. If a line says FAIL, send `/data/heliora_deploy/parked_check.txt`; it has no device details in it.

- The car is recognized as a Tesla Model Y, not MOCK
- Driving settings show the adjacent-vehicle buffer toggle (off by default)
- Speeds are in km/h

The first drive should be a quiet road. Keep supervising. The lateral buffer stays off until you turn it on. Speed-limit control and curve slow-down stay off until you turn them on.

On that first drive, confirm:

- The car fingerprints as `TESLA_MODEL_Y` with EPS firmware `TeMYG4_Main_0.0.0 (92),Y4OC003.11.2`
- With HelioraFSD on, the indicator alone starts a lane change after a second, and a turn below 32 km/h. Check your mirrors before you use it

### Speed control

After the install Heliora only steers, and Tesla's cruise control sets the speed. The home screen then says "speed control off: only steers". Stopping for red lights, speed limits and slowing for curves and roundabouts need speed control:

1. Read this first: it may disable automatic emergency braking. The panda passes Tesla's emergency braking through, but nobody has confirmed that Tesla still triggers it while openpilot controls the speed.
2. On the comma, open Settings, Developer, and turn on alpha longitudinal.

Useful params (optional, after you are happy with the install):

```bash
# turn the adjacent-vehicle buffer on
echo -n 1 > /data/params/d/HelioraLateralBuffer

# camera mount offset in meters, between -0.3 and 0.3
echo -n 0.05 > /data/params/d/CameraOffset
```

## 5. How to roll back

If Heliora does not boot cleanly, the health check tries to roll back by itself.

To roll back yourself, SSH in and run:

```bash
bash /data/heliora_deploy/heliora_rollback.sh
```

That restores the previous `/data/openpilot` backup when one exists. If there is no backup, it reinstalls the known-good `device` branch (comma v1.0.1 plus the Model Y fingerprint fix).

To force the known-good fallback even when a backup exists:

```bash
bash /data/heliora_deploy/heliora_rollback.sh --device
```

After rollback the comma reboots. Confirm the home screen returns, then drive only when you are ready to supervise.

## If something goes wrong

| What you see | What to do |
|---|---|
| `Permission denied (publickey)` when you SSH | Re-enter your GitHub username on the comma under Developer → SSH Keys |
| Installer keeps printing `no access yet` | The comma cannot reach GitHub. Check its Wi-Fi |
| `not enough free space` | Delete old routes from the comma, then run the installer again |
| `this release does not run on this comma` | Nothing was changed. Copy the lines above it and ask for a fixed release |
| Health check fails after boot | Wait for the automatic rollback and reboot. If the screen stays dark, run `heliora_rollback.sh --device` |
| You want the previous software back | `bash /data/heliora_deploy/heliora_rollback.sh` |

Never modify the `device` branch. It is the fallback.

This software is a personal development fork. It is not reviewed by comma.ai. Keep supervising the car at all times.

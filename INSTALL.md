# Install Heliora on a comma four

This guide is for the owner of the 2026 Tesla Model Y. You do not need to be a developer. Follow the steps in order. Keep the car parked, the comma powered, and yourself able to watch the comma screen.

Heliora is a private copy of openpilot. The comma downloads it over SSH using a key that only this comma holds.

## What you need

- A comma four already running openpilot, mounted in the Model Y
- The comma four powered (car on, or comma powered from USB)
- A laptop or phone that can join the same Wi-Fi as the comma, or a USB-C tether from the comma to a computer
- A GitHub account that can add a deploy key to the private Heliora repository (the owner of `i-am-penguin/Heliora`)
- About 15 minutes, plus a reboot

You will use three software branches:

| Branch | What it is | When to use it |
|---|---|---|
| `cloud/final-full` | Installable Heliora prebuilt for this Model Y | Normal install |
| `device` | comma's openpilot v1.0.1 plus the Model Y fingerprint fix | Known-good fallback. Never edit this branch |
| `master` | Source code used to build Heliora | Developers only |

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

## 3. Copy the installer onto the comma

The Heliora repository is private, so the comma cannot download the installer until a deploy key exists. Copy the installer from a computer that already has the Heliora files.

On your computer, from the Heliora folder:

```bash
ssh comma@192.168.43.1 "mkdir -p /data/heliora_deploy"
scp scripts/install/heliora_common.sh \
    scripts/install/heliora_install.sh \
    scripts/install/heliora_rollback.sh \
    scripts/install/heliora_healthcheck.sh \
    scripts/install/heliora_healthcheck.py \
    comma@192.168.43.1:/data/heliora_deploy/
```

If `scp` asks to trust the host, type `yes`.

## 4. Optional: dry run

A dry run creates the deploy key and prints what the installer would do. It does not replace openpilot and does not reboot.

On the comma (in the SSH window):

```bash
bash /data/heliora_deploy/heliora_install.sh --branch cloud/final-full --dry-run
```

You should see the deploy public key and the line `dry-run complete; no software was changed`.

## 5. Run the installer

On the comma:

```bash
bash /data/heliora_deploy/heliora_install.sh --branch cloud/final-full
```

The installer will:

1. Create `/data/heliora_deploy` if needed
2. Create a deploy key if the comma does not already have one
3. Print the public key
4. Wait until that key can read the private Heliora repository
5. Download `cloud/final-full` into `/data/openpilot.heliora`
6. Check that the download is the expected prebuilt (`git_src_commit`, aarch64 binaries, free space)
7. Move the current `/data/openpilot` aside as a backup
8. Put Heliora in `/data/openpilot`
9. Set safe default params (updates off, km/h on, UAE display on, speed-changing options off)
10. Reboot

When the public key appears, copy the whole line that starts with `ssh-ed25519`.

## 6. Add the deploy key on GitHub

The repository owner does this once:

1. Open the private Heliora repository on GitHub
2. Go to **Settings → Deploy keys → Add deploy key**
3. Title: `comma four Heliora`
4. Paste the public key
5. Leave **Allow write access** unchecked
6. Save

The installer keeps checking. When GitHub accepts the key, the install continues by itself. You do not need to type the install command again.

## 7. What success looks like

After the reboot:

- The comma screen comes back to the normal openpilot home screen
- SSH still works
- This command prints `HEALTHCHECK PASS`:

```bash
ssh comma@192.168.43.1 "bash /data/heliora_deploy/heliora_healthcheck.sh"
```

- The car is recognized as a Tesla Model Y, not MOCK
- Driving settings show the adjacent-vehicle buffer toggle (off by default)
- Speeds are in km/h

The first drive should be a quiet road. Keep supervising. The lateral buffer stays off until you turn it on. Speed-limit control and curve slow-down stay off until you turn them on.

On that first drive, confirm:

- The car fingerprints as `TESLA_MODEL_Y` with EPS firmware `TeMYG4_Main_0.0.0 (92),Y4OC003.11.2`
- `DAS_road` is present on the Tesla party bus
- Wiper polarity matches the stalk: wipers on should set the weather overlay, and wipers off should clear it

You can also install from the comma screen: **Settings → Software**, then enter the custom software URL for branch `cloud/final-full` if that screen accepts a branch URL. The SSH installer above is the path that uses a read-only deploy key for this private repository.

Useful params (optional, after you are happy with the install):

```bash
# turn the adjacent-vehicle buffer on
echo -n 1 > /data/params/d/HelioraLateralBuffer

# camera mount offset in meters, between -0.3 and 0.3
echo -n 0.05 > /data/params/d/CameraOffset
```

## 8. How to roll back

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
| Installer keeps printing `no access yet` | The deploy key is missing, pasted incompletely, or write access was required by mistake. Add the read-only key again |
| `not enough free space` | Delete old routes from the comma, then run the installer again |
| `git_src_commit mismatch` | Stop. Do not drive that download. Roll back and ask for a rebuilt `release-candidate` |
| Health check fails after boot | Wait for the automatic rollback and reboot. If the screen stays dark, run `heliora_rollback.sh --device` |
| You want the previous software back | `bash /data/heliora_deploy/heliora_rollback.sh` |

Never modify the `device` branch. It is the fallback.

This software is a personal development fork. It is not reviewed by comma.ai. Keep supervising the car at all times.

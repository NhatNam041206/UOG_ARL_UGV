# Field Run Checklist (P9.3)

**Status: BLOCKED.** The field run needs the robot, the camera, the approved freeze (P9.1 and the boss's `freeze.approved`), and the registry model synced to the laptop. None of these exist in the repository. This checklist is for the boss to run the field session. It is not a record of a run.

Before the run, the boss should confirm: the freeze verifies (`leafbot freeze verify`), the model is in the synced registry, and the camera config in `configs/cameras/` matches the mount.

## 1. Before leaving the lab

- [ ] Laptop plugged in, high-performance power plan, notifications off.
- [ ] `ARTIFACT_ROOT` points at the Google Drive for desktop folder (`MyDrive/leafbot`) and is reachable. Check with `scripts/check_env.py`.
- [ ] Registry synced: `leafbot models list --only-done` shows the frozen model. Note its `id` and its `weights_hash`.
- [ ] Freeze verifies: `leafbot freeze verify <freeze.yaml>`. Note the `freeze_id` and git SHA.
- [ ] Camera config checked (`flip_h`, `flip_v`, `rotate` in `configs/cameras/*.yaml`) against the mount. The camera has **not yet been tested in this repository**: do a 60-second test before the session.
- [ ] Recording space free on the Drive folder (note the free GB).

## 2. Start the system

1. Start the web app, reachable from the laptop and other devices on the LAN:

   ```bash
   leafbot web --host 0.0.0.0 --port 8000 --artifact-root "$ARTIFACT_ROOT"
   ```

2. Open `http://<laptop-ip>:8000/live` (or `http://127.0.0.1:8000/live` on the laptop).
3. Source: `camera:0` (or the device index that the OS reports). Model: the frozen model. Press **Start**. Confirm the overlay appears and the FPS and latency fill in.
4. Press **Start Recording**. The banner shows the recording directory (`ARTIFACT_ROOT/recordings/<session>/`). Write the session name in the field log.

Note: the MQTT sink is implemented (P7.4, `docs/DEPLOY_EDGE.md`, section 5) and is tested against an in-process broker. The real Mosquitto check is BLOCKED on the laptop (`mosquitto_sub` is not installed), and the motion module's subscription has not been tested. Decide before the run whether the motion module receives vision output; if not, control the robot as it is today and leave the MQTT sink off.

## 3. During the run (per segment, write in the field log)

- Start and end time (UTC), robot speed, bed or row, and light (sun, shade, overcast).
- Any stop, drop, or crash of the Live stream (note the banner or `dropped_frames` value).
- Obvious failures: leaves missed, soil or shadows accepted, leaves cut at the border.
- The plant IDs or positions covered (these feed the manifest later).

## 4. Stop and check the recording

1. Press **Stop Recording**, then **Stop** on the Live page.
2. Check the session folder: `frame_NNNNNN.jpg` files and `index.csv` (frame_id, timestamp, filename). Frame count and timestamps should be monotonic.
3. Replay the recording through the same model to confirm it is readable:

   ```bash
   leafbot run --source replay:"$ARTIFACT_ROOT/recordings/<session>" --detector <backend> --out <tmp>/replay_check
   ```

   The JSON Lines output should have one record per recorded frame.

## 5. Archive (what to keep)

Copy these to `ARTIFACT_ROOT/field/<YYYY-MM-DD>/` and never change them afterwards:

- [ ] The recording folder `recordings/<session>/` (JPEG frames and `index.csv`).
- [ ] The replay-check JSON Lines output.
- [ ] `freeze.yaml`, `freeze.approved`, and the registry entry for the model used.
- [ ] The field log (times, light, plants, failures) and any screenshots of the Live page.
- [ ] A `SHA256SUMS` file for everything above, created after the copy.

The archive is **field data, not test data**. Do not add it to the locked test split, and do not train or tune on it without the boss's decision. Any new data goes through the normal labeling and split rules in `docs/DATA.md`.

## 6. Open items for the boss

- The field run is not done. Results will be reported only from recorded run folders.
- The camera path, Live page under a real camera, the MQTT output, and the robot integration are all unverified in this repository.

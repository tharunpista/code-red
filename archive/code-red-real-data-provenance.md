# CODE RED — Real Data Sample Provenance

## Source

- Dataset: Dynamic Intelligence — Humanoid Robot Training Dataset
- URL: https://huggingface.co/datasets/DynamicIntelligence/humanoid-robots-training-dataset
- License: CC BY-NC 4.0
- Selected episode: `episode_000015`
- Downloaded files: `episode_000015.mp4` and `episode_000015.parquet`

## Local validation

- Video size: 9,036,658 bytes
- Trajectory size: 136,995 bytes
- Parquet rows: 551
- Episode index: 15
- Instruction: `Pick up the two items on the floor and put them on the bed.`
- Video/trajectory pairing: verified by matching episode index and frame/timestamp records.

Observed Parquet columns: `episode_index`, `frame_index`, `timestamp`, `observation.camera_pose`, `observation.left_hand`, `observation.right_hand`, `action.camera_delta`, `action.left_hand_delta`, `action.right_hand_delta`, `language_instruction`, `next.done`.

This is real public dataset content. It is separate from the synthetic simulator outputs and must not be presented as G1/GR00T execution data.

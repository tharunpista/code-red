# Models

`hand_landmarker.task`: Google MediaPipe Hand Landmarker (float16, version 1), downloaded from
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
Licence: Apache-2.0 (Google). Runs on CPU via `@mediapipe/tasks-vision` (npm, Apache-2.0).
Output per hand: 21 image keypoints plus 21 3D "world" keypoints in metres (origin near the hand centre).

Measured on this project's laptop (i7-8665U, no GPU), inside the Electron app: model load 0.5 s,
83 ms per 960x1280 photo (~12 fps; smaller video frames run faster).

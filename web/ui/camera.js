// Shared webcam opener for the Human arm, Body mocap and Teach views.
// Laptops with Windows Hello have two cameras: the normal one and an infrared (IR) one. Asking for "any camera"
// can return the IR sensor (dark, grainy, useless for MediaPipe), so after the first grant, when device labels are
// readable, an IR camera is swapped for the normal one.
const SIZE = { width: 640, height: 480 };
const isIR = (label) => /(^|[^a-z])(ir|infrared)([^a-z]|$)/i.test(label || '');

const MESSAGES = {
  NotAllowedError: 'camera access was blocked. Allow it in Windows Settings > Privacy & security > Camera ("Let desktop apps access your camera") and try again.',
  NotFoundError: 'no camera was found. Plug one in or check that it is enabled in Device Manager.',
  NotReadableError: 'the camera is in use by another app (Teams, Zoom, the Camera app, another CODE RED window). Close it and try again.',
  OverconstrainedError: 'the camera does not support 640x480.',
};

export function cameraError(err) {
  return 'Webcam unavailable: ' + (MESSAGES[err && err.name] || (err && err.message) || String(err));
}

export async function openCamera() {
  let stream = await navigator.mediaDevices.getUserMedia({ video: SIZE });
  const track = stream.getVideoTracks()[0];
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  const current = cams.find((c) => c.deviceId === track.getSettings().deviceId);
  const normal = cams.find((c) => !isIR(c.label));
  if (current && isIR(current.label) && normal) {
    track.stop();
    stream = await navigator.mediaDevices.getUserMedia({ video: { ...SIZE, deviceId: { exact: normal.deviceId } } });
  }
  return { stream, label: (cams.find((c) => c.deviceId === stream.getVideoTracks()[0].getSettings().deviceId) || {}).label || 'camera' };
}

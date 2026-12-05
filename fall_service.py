"""RGB pose suspicions; clients verify static floor postures with depth."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
from io import BytesIO
import logging
import math
import os
from pathlib import Path
import threading
import time
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from fall_detector import (BODY_JOINTS, MultiPersonFallTracker, center_point,
                           visible_hips, visible_image_point)


ALGORITHM = "yolov8n-pose-fall-v6"
MAX_FRAME_BYTES = 256 * 1024
MAX_FRAME_EDGE = 640
MODEL_EDGE = 416
MAX_SESSIONS = 8
SESSION_IDLE_SECONDS = 30
MAX_FRAME_GAP_SECONDS = 1
MIN_SEPARATION_NORMALIZED = .12
LOGGER = logging.getLogger("uvicorn.error").getChild("fall_ai")
# COCO pose indices mapped to the landmark indices FallDetector consumes.
LANDMARKS = {5: 11, 6: 12, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28}


class FrameError(ValueError):
    pass


class PoseBatch(list):
    """Keep detector boxes beside the unchanged poses used by fall/depth logic."""
    def __init__(self):
        super().__init__()
        self.detections = []


def partial_body_segments(keypoints, bbox, pad, size):
    """Propose real joints from one detection for RGB-D verification."""
    if max(keypoints[[11, 12], 2]) >= .5:
        return []
    x, y, w, h = bbox
    width, height = size
    if w <= 0 or h <= 0 or y+h < .55:
        return []
    choices = []
    for start, end in ((13, 15), (14, 16), (5, 7), (6, 8)):
        joints = keypoints[[start, end]]
        quality = float(min(joints[:, 2]))
        if quality < .65:
            continue
        points = (joints[:, :2] - pad) / size
        if not all(x <= px <= x+w and y <= py <= y+h and 0 <= px < 1 and 0 <= py < 1
                   for px, py in points):
            continue
        dx, dy = abs(joints[1, :2] - joints[0, :2])
        if max(dx, dy) < 12:
            continue
        if start in (5, 6):
            # A horizontal arm alone also occurs in a seated person. Require
            # an independent head-to-shoulder axis from this detection.
            heads = keypoints[[0, 3 if start == 5 else 4]]
            heads = [p for p in heads if p[2] >= .65 and
                     all(lo <= n < hi for n, lo, hi in zip((p[:2]-pad)/size, (x,y), (x+w,y+h)))]
            if not heads or w*width < 1.1*h*height:
                continue
            head = max(heads, key=lambda p: p[2])
            hx, hy = abs(head[:2] - joints[0, :2])
            if hx < 8 or hy > .7*hx or dy > .85*dx:
                continue
            reason = 'OCCLUDED_UPPER_BODY'
        elif dx >= max(12., .25*w*width) and dy <= .35*dx:
            reason = 'OCCLUDED_HORIZONTAL_SHIN'
        else:
            # For overlapping legs one very clear knee/ankle pair can request
            # depth. The Pi still rejects a vertical shin in physical space.
            other = keypoints[[14, 16] if start == 13 else [13, 15]]
            second_leg = (min(other[:, 2]) >= .65 and
                          all(x <= px <= x+w and y <= py <= y+h for px, py in (other[:,:2]-pad)/size))
            if (quality < (.75 if second_leg else .85) or min(points[:, 1]) < .55
                    or os.getenv('FLOOR_END_ON_ENABLED', 'true').lower() != 'true'):
                continue
            reason = 'OCCLUDED_END_ON_SHIN'
        choices.append((quality, (start, end), points.tolist(), reason))
    # Elbows may be outside the image. The nose must lie horizontally beyond
    # BOTH shoulders, so a frontal upright head over two shoulders is rejected.
    if w*width >= 1.1*h*height and min(keypoints[[0, 5, 6], 2]) >= .70:
        head, left, right = keypoints[[0, 5, 6], :2]
        offsets = head - np.array([left, right])
        if (offsets[0, 0]*offsets[1, 0] > 0 and np.all(abs(offsets[:, 0]) >= 8)
                and np.all(abs(offsets[:, 1]) <= .70*abs(offsets[:, 0]))):
            side = (5, 6)[int(np.argmin(abs(offsets[:, 0])))]
            points = (keypoints[[side, 0], :2]-pad)/size
            if all(x <= px < x+w and y <= py < y+h for px, py in (keypoints[[0,5,6], :2]-pad)/size):
                choices.append((float(min(keypoints[[0,5,6],2])), (side, 0), points.tolist(), 'OCCLUDED_HEAD_SHOULDER'))
    return choices


def decode_frame(data):
    try:
        with Image.open(BytesIO(data), formats=("JPEG",)) as source:
            width, height = source.size
            if not (32 <= width <= MAX_FRAME_EDGE and 32 <= height <= MAX_FRAME_EDGE):
                raise FrameError("INVALID_FRAME_DIMENSIONS")
            return source.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise FrameError("INVALID_JPEG") from None


class PoseModel:
    def __init__(self, model_path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        metadata = self.session.get_modelmeta().custom_metadata_map
        if (len(inputs) != 1 or inputs[0].type != "tensor(float)" or len(inputs[0].shape) != 4
                or metadata.get("task") != "pose" or metadata.get("kpt_shape") != "[17, 3]"
                or any(isinstance(actual, int) and actual != expected
                       for actual, expected in zip(inputs[0].shape, (1, 3, MODEL_EDGE, MODEL_EDGE)))):
            raise ValueError("Expected a raw YOLOv8n pose export with 17 keypoints")
        self.input_name = inputs[0].name

    def poses(self, frame):
        width, height = frame.size
        scale = MODEL_EDGE / max(width, height)
        resized_width, resized_height = round(width * scale), round(height * scale)
        x = (MODEL_EDGE - resized_width) // 2
        y = (MODEL_EDGE - resized_height) // 2
        canvas = Image.new("RGB", (MODEL_EDGE, MODEL_EDGE), (114, 114, 114))
        canvas.paste(frame.resize((resized_width, resized_height), Image.Resampling.BILINEAR), (x, y))
        pixels = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None]
        tensor = np.ascontiguousarray(pixels) / np.float32(255)
        outputs = self.session.run(None, {self.input_name: tensor})
        if len(outputs) != 1 or outputs[0].ndim != 3 or outputs[0].shape[:2] != (1, 56):
            raise RuntimeError("Unexpected YOLO pose output")
        rows = outputs[0][0].T
        rows = rows[(rows[:, 4] >= .35) & np.isfinite(rows).all(axis=1)
                    & (rows[:, 2] > 0) & (rows[:, 3] > 0)]
        if not len(rows):
            return PoseBatch()
        rows = rows[np.argsort(-rows[:, 4], kind="stable")[:128]]
        poses = PoseBatch()
        centers, half = rows[:, :2], rows[:, 2:4] / 2
        minimums, maximums = centers - half, centers + half
        areas = rows[:, 2] * rows[:, 3]
        remaining = np.arange(len(rows))
        while remaining.size and len(poses.detections) < 8:
            index, remaining = remaining[0], remaining[1:]
            pose_index = None
            keypoints = rows[index, 5:].reshape(17, 3)
            left, top = np.maximum(0., (minimums[index] - (x, y)) / (resized_width, resized_height))
            right, bottom = np.minimum(1., (maximums[index] - (x, y)) / (resized_width, resized_height))
            box = [float(left), float(top), float(right-left), float(bottom-top)]
            segments = partial_body_segments(keypoints, box, (x, y), (resized_width, resized_height))
            if rows[index, 4] < .4 and not segments:
                continue
            if np.any(keypoints[[11, 12], 2] >= .5):
                pose = [{"x": 0., "y": 0., "visibility": 0.} for _ in range(33)]
                for coco, expected in LANDMARKS.items():
                    point_x, point_y, confidence = keypoints[coco]
                    # Undo letterbox padding without clipping points into the image.
                    pose[expected] = {"x": float((point_x - x) / resized_width),
                                      "y": float((point_y - y) / resized_height),
                                      "visibility": float(confidence)}
                if visible_hips(pose):
                    pose_index = len(poses)
                    poses.append(pose)
            if right > left and bottom > top:
                poses.detections.append({"pose_index": pose_index,
                    "bbox": box, "partial_segments": segments,
                    "confidence": float(np.clip(rows[index, 4], 0., 1.))})
            overlap = np.maximum(0, np.minimum(maximums[index], maximums[remaining])
                                 - np.maximum(minimums[index], minimums[remaining])).prod(axis=1)
            remaining = remaining[overlap / (areas[index] + areas[remaining] - overlap) < .45]
        return poses


@dataclass
class Observation:
    tracker: MultiPersonFallTracker
    received_at: float
    frame_size: tuple[int, int]
    digest: bytes = b""
    confidence: float | None = None
    person: dict | None = None
    detection_kind: str | None = None
    visual_review_eligible: bool = False
    sample_at: float = 0.
    capture_timed: bool = False
    camera_moving: bool = False
    overlay: dict | None = None
    floor_candidates: dict = field(default_factory=dict)
    floor_candidate: dict | None = None
    partial_track: dict | None = None
    ground_people: list = field(default_factory=list)
    observation_tracks: dict = field(default_factory=dict)
    observation_candidate: dict | None = None
    tracking_revision: str = field(default_factory=lambda: str(uuid4()))


def overlay_result(poses, tracks, width, height, captured_at, moving):
    by_pose = {track["pose_index"]: track for track in tracks}
    detections = []
    for detection in getattr(poses, "detections", [])[:8]:
        track = by_pose.get(detection["pose_index"])
        state = "PERSON"
        if track:
            state = {"SUSPECTED_FALL": "SUSPECTED_FALL",
                     "SUSPECTED_PERSON_ON_FLOOR": "PERSON_ON_FLOOR",
                     "CHECKING": "OBSERVING", "HORIZONTAL_POSTURE": "OBSERVING"}.get(track["state"], "PERSON")
        detections.append({"track_id": track["person_id"] if track else None,
                           "bbox": detection["bbox"], "confidence": detection["confidence"], "state": state})
    stamp = (datetime.fromtimestamp(captured_at, timezone.utc).isoformat()
             if captured_at is not None else None)
    return {"width": width, "height": height, "captured_at": stamp,
            "camera_moving": moving, "detections": detections}


def pose_points(pose, joints):
    return [visible_image_point(pose[i]) if i < len(pose) else None for i in joints]


def person_geometry(poses, pose_index, width, height, depth_joints):
    points = pose_points(poses[pose_index], depth_joints)
    if any(point is None for point in points):
        return None
    hip_center = center_point(visible_hips(poses[pose_index]).values())
    for index, pose in enumerate(poses):
        if index == pose_index:
            continue
        other_hips = visible_hips(pose)
        body = [point for point in pose_points(pose, BODY_JOINTS) if point is not None]
        xs, ys = zip(*body)
        if any(min(xs) <= x <= max(xs) and min(ys) <= y <= max(ys) for x, y in points):
            return None
        # Nearby tracks can be confused during matching or depth sampling.
        if math.dist(hip_center, center_point(other_hips.values())) < MIN_SEPARATION_NORMALIZED:
            return None
    for box in getattr(poses, "detections", []):
        if box["pose_index"] is not None:
            continue
        x, y, box_width, box_height = box["bbox"]
        if any(x <= px <= x + box_width and y <= py <= y + box_height for px, py in points):
            return None
    visible = [point for point in pose_points(poses[pose_index], BODY_JOINTS) if point is not None]
    xs, ys = zip(*visible)
    box = [min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)]
    for detection in getattr(poses, "detections", []):
        if detection["pose_index"] == pose_index:
            box = detection["bbox"]
            break
    roles = {23: 'hip', 24: 'hip', 25: 'knee', 26: 'knee', 27: 'ankle', 28: 'ankle',
             11: 'shoulder', 12: 'shoulder'}
    return {"image_width": width, "image_height": height, "bbox": box,
            "keypoint_roles": [roles.get(joint, 'body') for joint in depth_joints],
            "keypoints": [{"x": x, "y": y} for x, y in points]}


def ground_people_result(poses, tracks, width, height):
    """Reuse this inference's reliable, isolated feet for RGB-D zone projection.

    A box bottom is not a measured foot. Missing/occluded ankles therefore do
    not become ground anchors, and ambiguous neighbouring people stay unknown.
    """
    people = []
    confidence_by_pose = {item['pose_index']: item['confidence']
                          for item in getattr(poses, 'detections', [])}
    for track in tracks[:8]:
        index = track['pose_index']
        if track['state'] == 'AMBIGUOUS_PERSON':
            continue
        pose = poses[index]
        if any(len(pose) <= joint or pose[joint].get('visibility', 0.) < .65 for joint in (27, 28)):
            continue
        geometry = person_geometry(poses, index, width, height, (27, 28))
        if geometry is None:
            continue
        confidence = min(confidence_by_pose.get(index, 0.),
                         *(pose[joint]['visibility'] for joint in (27, 28)))
        if confidence < .5:
            continue
        people.append({**geometry, 'track_id': track['person_id'], 'confidence': float(confidence)})
    return people


def depth_floor_candidate(state, poses, tracks, width, height, now, moving, observation_seconds):
    """An end-on image is ambiguous; only depth can establish a low 3-D body.

    This does not set suspected_fall or bypass staff camera review. Keep a
    continuous, bounded view of the same track before asking Pi to measure it.
    """
    current = {}
    ready = []
    for track in tracks if os.getenv('FLOOR_END_ON_ENABLED', 'true').lower() == 'true' else ():
        if track['state'] == 'AMBIGUOUS_PERSON':
            continue
        index = track['pose_index']
        pose = poses[index]
        choices = []
        for hip, knee, ankle in ((23, 25, 27), (24, 26, 28)):
            first = visible_image_point(pose[hip]) if hip < len(pose) else None
            if first is None or first[1] <= .45:
                continue
            for support in (ankle, knee):
                second = visible_image_point(pose[support]) if support < len(pose) else None
                if second is not None:
                    length = math.hypot((first[0]-second[0])*width, (first[1]-second[1])*height)
                    if length >= 12.:
                        choices.append((support in (27, 28), length, (hip, support)))
        if not choices:
            continue
        joints = max(choices)[2]
        person = person_geometry(poses, index, width, height, joints)
        if person is None:
            continue
        tid = track['person_id']
        prior = state.floor_candidates.get(tid)
        center = track['center']
        continuous = (prior is not None and 0. < now-prior['last'] <= 1.
                      and math.dist(center, prior['center']) <= .08)
        since = prior['since'] if continuous else now
        current[tid] = {'since': since, 'last': now, 'center': center}
        detector = state.tracker.tracks[tid]['detector']
        # This starts a depth check, so it can use the early observation window.
        threshold = min(observation_seconds, detector.floor_confirm_seconds)
        if detector.floor_enabled and now-since >= threshold:
            candidate = {'reason': 'END_ON_LOWER_BODY', 'confidence': .55, 'track_id': tid,
                          'ground_confirmation_required': True, 'visual_review_eligible': False,
                          'person': {**person, 'track_id': tid, 'tracking_revision': state.tracking_revision}}
            if moving:
                detection = next((item for item in getattr(poses, 'detections', ())
                                  if item['pose_index'] == index), None)
                if detection is None or detection['confidence'] < .4:
                    continue
                candidate['moving_probe'] = {
                    'continuous_duration_sec': round(now-since, 3),
                    'person_confidence': detection['confidence'],
                    'min_keypoint_confidence': min(float(pose[joint].get('visibility', 0.)) for joint in joints),
                }
            ready.append(candidate)
    state.floor_candidates = current
    return ready[0] if len(ready) == 1 else None


def occluded_body_candidate(state, poses, width, height, now, confirm_seconds):
    prior, state.partial_track = state.partial_track, None
    boxes = getattr(poses, 'detections', ())
    if len(boxes) != 1 or not boxes[0].get('partial_segments'):
        return None
    detection = boxes[0]
    choices = detection['partial_segments']
    # Keep the same visible limb when confidence ordering changes.
    quality, side, points, reason = max(choices, key=lambda seg: (prior is not None and seg[1] == prior['side'], seg[0]))
    continuous = (prior is not None and prior['side'] == side
                  and 0 < now-prior['last'] <= MAX_FRAME_GAP_SECONDS
                  and all(math.dist(a, b) <= .06 for a, b in zip(points, prior['points'])))
    if continuous:
        tid, since = prior['track_id'], prior['since']
        if prior['moving'] != state.camera_moving:
            since = now
    else:
        tid, since = state.tracker.next_person_id, now
        state.tracker.next_person_id += 1
    state.partial_track = dict(track_id=tid, since=since, last=now, points=points, side=side, moving=state.camera_moving)
    item = state.overlay['detections'][0]
    item['track_id'] = tid
    if not continuous or now-since < confirm_seconds:
        return None
    item['state'] = 'OBSERVING'
    if prior['last'] - since < confirm_seconds:
        LOGGER.info('FALL_PARTIAL_DEPTH_PROBE track_id=%d reason=%s moving=%s', tid, reason, state.camera_moving)
    roles = {'OCCLUDED_UPPER_BODY': ['shoulder', 'elbow'], 'OCCLUDED_HEAD_SHOULDER': ['shoulder', 'head']}
    person = dict(track_id=tid, tracking_revision=state.tracking_revision, bbox=detection['bbox'],
                  image_width=width, image_height=height,
                  keypoint_roles=roles.get(reason, ['knee', 'ankle']),
                  keypoints=[dict(x=x, y=y) for x, y in points])
    probe = dict(reason=reason, track_id=tid, person=person, confidence=.55,
                 ground_confirmation_required=True, visual_review_eligible=False)
    if state.camera_moving:
        probe['moving_probe'] = dict(continuous_duration_sec=round(now-since, 3),
                                    min_keypoint_confidence=quality, person_confidence=detection['confidence'])
    return probe


def early_observation_candidate(state, poses, tracks, width, height, now, confirm_seconds):
    """Request a bounded look at one isolated person, without declaring a fall.

    This reuses the current pose inference. Image motion is deliberately not
    treated as a fall velocity: low horizontal posture can request a stop even
    while the robot moves, but depth/stationary review still decides an alert.
    """
    detections = {item['pose_index']: item for item in getattr(poses, 'detections', [])
                  if item.get('pose_index') is not None}
    current, ready = {}, []
    for track in tracks:
        metrics = track['metrics']
        index, tid = track['pose_index'], track['person_id']
        detection = detections.get(index)
        if track['state'] == 'AMBIGUOUS_PERSON' or detection is None:
            continue
        angle, hip_y = metrics.get('body_axis_angle_deg'), metrics.get('hip_y_normalized')
        body_model = metrics.get('body_model')
        detector = state.tracker.tracks[tid]['detector']
        partial = body_model in ('SIDE_TORSO', 'THIGH')
        horizontal = (isinstance(angle, (int, float)) and
                      (angle >= max(65., detector.angle_threshold)
                       if partial or body_model == 'LOWER_BODY' else
                       angle >= detector.angle_threshold or
                       metrics.get('aspect_ratio', 0.) >= .95 and angle >= 40.))
        if (not horizontal or not isinstance(hip_y, (int, float)) or hip_y <= .45
                or detection['confidence'] < .4):
            continue
        geometry = person_geometry(poses, index, width, height, metrics['depth_joints'])
        if geometry is None:
            continue
        reason = 'PARTIAL_LOW_HORIZONTAL_POSTURE' if partial else 'LOW_HORIZONTAL_POSTURE'
        prior = state.observation_tracks.get(tid)
        # The tracker already checks identity using shared hips and excludes
        # ambiguous people. Body visibility can change as the robot turns.
        continuous = prior is not None and 0. < now - prior['last'] <= MAX_FRAME_GAP_SECONDS
        since = prior['since'] if continuous else now
        if track['state'] == 'SUSPECTED_PERSON_ON_FLOOR' and detector.floor_since is not None:
            since = min(since, detector.floor_since)
        current[tid] = {'since': since, 'last': now}
        duration = now - since
        if duration + 1e-9 < confirm_seconds:
            continue
        qualities = [float(poses[index][joint].get('visibility', 1.)) for joint in BODY_JOINTS
                     if joint < len(poses[index]) and visible_image_point(poses[index][joint]) is not None]
        ready.append({'version': 1, 'track_id': tid, 'tracking_revision': state.tracking_revision, 'reason': reason,
                      'phase': 'OBSERVATION_CANDIDATE',
                      'continuous_duration_sec': round(duration, 3),
                      'body_axis_angle_deg': angle, 'hip_y': hip_y, 'body_model': body_model,
                      'bbox': geometry['bbox'],
                      'visual_quality': {'person_confidence': detection['confidence'],
                                         'min_keypoint_confidence': min(qualities),
                                         'ground_confirmation_required': True}})
    # A moving end-on view is sent only as a depth probe. Pi must verify its
    # height before offering a motion hold, even if the RGB track is stable.
    end_on = state.floor_candidate if not state.camera_moving else None
    if end_on is not None and end_on['reason'] == 'END_ON_LOWER_BODY' and end_on['track_id'] not in current:
        tid = end_on['track_id']
        prior = state.floor_candidates.get(tid)
        track = next((item for item in tracks if item['person_id'] == tid), None)
        if prior is not None and track is not None:
            index = track['pose_index']
            detection = detections.get(index)
            if detection is not None and detection['confidence'] >= .4:
                hips = visible_hips(poses[index])
                ready.append({'version': 1, 'track_id': tid, 'tracking_revision': state.tracking_revision,
                              'reason': 'END_ON_LOWER_BODY',
                              'phase': 'OBSERVATION_CANDIDATE',
                              'continuous_duration_sec': round(now-prior['since'], 3),
                              'body_axis_angle_deg': None, 'hip_y': center_point(hips.values())[1],
                              'body_model': 'END_ON_LOWER_BODY', 'bbox': end_on['person']['bbox'],
                              'visual_quality': {'person_confidence': detection['confidence'],
                                                 'min_keypoint_confidence': min(float(poses[index][joint].get('visibility', 1.))
                                                     for joint in BODY_JOINTS if joint < len(poses[index])
                                                     and visible_image_point(poses[index][joint]) is not None),
                                                 'ground_confirmation_required': True}})
    state.observation_tracks = current
    # Only one control candidate crosses the link. Boxes for other people still
    # share the same inference and remain available through normal metadata.
    ready.sort(key=lambda item: (item['reason'] != 'LOW_HORIZONTAL_POSTURE',
                                 -item['continuous_duration_sec'], item['track_id']))
    return ready[0] if ready else None


class FallService:
    def __init__(self, model, observation_confirm_seconds=None):
        self.model = model
        self.observation_confirm_seconds = (float(os.getenv('FALL_OBSERVATION_CONFIRM_SEC', '1.0'))
                                            if observation_confirm_seconds is None else observation_confirm_seconds)
        if (not isinstance(self.observation_confirm_seconds, (int, float))
                or not math.isfinite(self.observation_confirm_seconds)
                or not .5 <= self.observation_confirm_seconds <= 2.):
            raise ValueError('FALL_OBSERVATION_CONFIRM_SEC must be between 0.5 and 2.0')
        self.sessions = {}
        self.inference_lock = threading.Lock()

    def prune(self, now):
        self.sessions = {key: state for key, state in self.sessions.items()
                         if now - state.received_at <= SESSION_IDLE_SECONDS}

    def observe(self, session, data, received_at, captured_at=None, camera_moving=False):
        if not self.inference_lock.acquire(blocking=False):
            raise HTTPException(429, "FALL_BUSY")
        try:
            self.prune(received_at)
            state = self.sessions.get(session)
            if state is None and len(self.sessions) >= MAX_SESSIONS:
                raise HTTPException(429, "FALL_SESSION_LIMIT")
            digest = hashlib.sha256(data).digest()
            sample_at = received_at if captured_at is None else captured_at
            capture_timed = captured_at is not None
            if (state is not None and received_at - state.received_at <= MAX_FRAME_GAP_SECONDS
                    and digest == state.digest and state.capture_timed == capture_timed
                    and state.camera_moving == camera_moving
                    and (not capture_timed or sample_at == state.sample_at)):
                return result(state.confidence, state.person, state.detection_kind, state.overlay,
                              state.visual_review_eligible, state.floor_candidate, state.ground_people,
                              state.observation_candidate)
            if (state is not None and capture_timed and state.capture_timed
                    and sample_at <= state.sample_at):
                raise FrameError("FALL_FRAME_OUT_OF_ORDER")

            with decode_frame(data) as frame:
                width, height = frame.size
                poses = self.model.poses(frame)
            if (state is None or received_at - state.received_at > MAX_FRAME_GAP_SECONDS
                    or state.frame_size != (width, height) or state.capture_timed != capture_timed
                    or sample_at - state.sample_at > MAX_FRAME_GAP_SECONDS):
                state = Observation(MultiPersonFallTracker(max_distance=.25, allow_partial=True),
                                    received_at, (width, height),
                                    sample_at=sample_at, capture_timed=capture_timed, camera_moving=camera_moving)
            if state.camera_moving != camera_moving:
                # Keep continuity for the early hold, but require new evidence
                # for a fall alert after the change in camera motion.
                for track in state.tracker.tracks.values():
                    track['detector'].reset_pose()
                state.floor_candidates.clear()
                state.confidence = state.detection_kind = None
                state.camera_moving = camera_moving
            tracks, _, _, _ = state.tracker.update(poses, width, height, sample_at,
                                                 allow_transition=not camera_moving)
            state.overlay = overlay_result(poses, tracks, width, height, captured_at, camera_moving)
            state.overlay['tracking_revision'] = state.tracking_revision
            state.ground_people = ground_people_result(poses, tracks, width, height)
            previous_floor = state.floor_candidate
            floor = depth_floor_candidate(
                state, poses, tracks, width, height, sample_at, camera_moving, self.observation_confirm_seconds)
            if os.getenv('FLOOR_POSTURE_ENABLED', 'true').lower() == 'true':
                partial = occluded_body_candidate(state, poses, width, height, sample_at, self.observation_confirm_seconds)
                floor = floor or partial
            state.floor_candidate = floor
            if (camera_moving and floor is not None and
                    (previous_floor is None or floor['track_id'] != previous_floor['track_id'])):
                LOGGER.info('FALL_MOVING_DEPTH_PROBE track_id=%d revision=%s duration_sec=%.3f',
                            floor['track_id'], state.tracking_revision, floor['moving_probe']['continuous_duration_sec'])
            previous = state.observation_candidate
            candidate = early_observation_candidate(
                state, poses, tracks, width, height, sample_at, self.observation_confirm_seconds)
            state.observation_candidate = candidate
            if candidate is not None and (
                    previous is None or candidate['track_id'] != previous['track_id']):
                LOGGER.info('FALL_OBSERVATION_CANDIDATE track_id=%d revision=%s reason=%s duration_sec=%.3f moving=%s',
                            candidate['track_id'], candidate['tracking_revision'], candidate['reason'],
                            candidate['continuous_duration_sec'], camera_moving)
            triggers = [track for track in tracks if track["triggered"]]
            # A track missing from this frame cannot complete a prior transition.
            for track in state.tracker.tracks.values():
                if track["seen"] != sample_at:
                    track["detector"].reset_pose()
            state.received_at = received_at
            state.digest = digest
            state.sample_at = sample_at
            previous_person = state.person
            state.person = None
            state.visual_review_eligible = False
            # A static-posture suspicion is current-frame evidence, not a
            # sticky event that can be attached to another person's later image.
            transition_tracks = [track for track in tracks if track["state"] == "SUSPECTED_FALL"]
            transition_visible = bool(transition_tracks)
            if state.detection_kind == "PERSON_ON_FLOOR" or (
                    state.detection_kind == "FALL_TRANSITION" and not transition_visible):
                state.confidence, state.detection_kind = None, None
            floor_tracks = [track for track in tracks if track["state"] == "SUSPECTED_PERSON_ON_FLOOR"]
            if triggers:
                scores = [track["metrics"]["confidence"] for track in triggers
                          if track["metrics"]["confidence"] is not None]
                if scores:
                    state.confidence = max(scores)
                    kinds = {track["metrics"].get("detection_kind", "FALL_TRANSITION") for track in triggers}
                    state.detection_kind = "PERSON_ON_FLOOR" if kinds == {"PERSON_ON_FLOOR"} else "FALL_TRANSITION"
                if len(triggers) == 1 and scores:
                    # Geometry is valid only for that person's actual trigger frame.
                    trigger = triggers[0]
                    metrics = trigger["metrics"]
                    state.person = person_geometry(poses, trigger["pose_index"], width, height,
                                                   metrics["depth_joints"])
                    if state.person is not None:
                        state.person.update(track_id=trigger['person_id'], tracking_revision=state.tracking_revision)
                    state.visual_review_eligible = metrics["visual_review_eligible"] and state.person is not None
                    LOGGER.warning("FALL_RGB_SUSPICION kind=%s track_id=%d body_model=%s depth_points=%s "
                                   "visual_review_eligible=%s", state.detection_kind, trigger["person_id"],
                                   metrics["body_model"], state.person is not None, state.visual_review_eligible)
            elif (state.detection_kind == "FALL_TRANSITION" and previous_person is not None
                  and len(transition_tracks) == 1 and transition_tracks[0]['person_id'] == previous_person['track_id']):
                track = transition_tracks[0]
                state.person = person_geometry(poses, track['pose_index'], width, height, track['metrics']['depth_joints'])
                if state.person is not None:
                    state.person.update(track_id=track['person_id'], tracking_revision=state.tracking_revision)
            elif floor_tracks and state.detection_kind != "FALL_TRANSITION":
                state.confidence = max(track["metrics"]["confidence"] for track in floor_tracks)
                state.detection_kind = "PERSON_ON_FLOOR"
                if len(floor_tracks) == 1:
                    track = floor_tracks[0]
                    metrics = track["metrics"]
                    state.person = person_geometry(poses, track["pose_index"], width, height,
                                                   metrics["depth_joints"])
                    if state.person is not None:
                        state.person.update(track_id=track['person_id'], tracking_revision=state.tracking_revision)
                    state.visual_review_eligible = metrics["visual_review_eligible"] and state.person is not None
            self.sessions[session] = state
            return result(state.confidence, state.person, state.detection_kind, state.overlay,
                          state.visual_review_eligible, state.floor_candidate, state.ground_people,
                          state.observation_candidate)
        finally:
            self.inference_lock.release()

    async def expire(self):
        while True:
            await asyncio.sleep(5)
            if self.inference_lock.acquire(blocking=False):
                try:
                    self.prune(time.monotonic())
                finally:
                    self.inference_lock.release()


def result(confidence, person=None, detection_kind=None, overlay=None, visual_review_eligible=False, floor_candidate=None,
           ground_people=None, observation_candidate=None):
    value = {"suspected_fall": confidence is not None, "confidence": confidence, "algorithm": ALGORITHM}
    value.update(ground_people_version=1, ground_people=ground_people or [])
    value['observation_candidate_version'] = 1
    if observation_candidate is not None:
        value['observation_candidate'] = observation_candidate
    if confidence is not None:
        value["detection_kind"] = detection_kind or "FALL_TRANSITION"
        value["ground_confirmation_required"] = detection_kind == "PERSON_ON_FLOOR"
        if detection_kind == "PERSON_ON_FLOOR":
            value["visual_review_eligible"] = visual_review_eligible
    if person is not None:
        value["person"] = person
    if overlay is not None:
        value["overlay"] = overlay
    if floor_candidate is not None and confidence is None:
        key = "moving_floor_candidate" if "moving_probe" in floor_candidate else "floor_candidate"
        value[key] = floor_candidate
    return value


def frame_context(headers, now=None):
    """Acquisition time drives kinetics; receipt time is only for server expiry."""
    raw = headers.get("X-Fall-Captured-At")
    moving = headers.get("X-Fall-Camera-Moving")
    if moving is not None and moving not in ("true", "false"):
        raise FrameError("INVALID_FALL_CAMERA_MOTION")
    if raw is None:
        if moving is not None:
            raise FrameError("FALL_MOTION_REQUIRES_CAPTURE_TIME")
        return None, False
    try:
        if not 16 <= len(raw) <= 40:
            raise ValueError()
        stamp = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if stamp.utcoffset() is None:
            raise ValueError()
        captured_at = stamp.timestamp()
    except (ValueError, OverflowError):
        raise FrameError("INVALID_FALL_CAPTURE_TIME") from None
    now = datetime.now(timezone.utc).timestamp() if now is None else now
    # Capture order and inter-frame gaps are checked within the camera stream.
    # The wall-clock check is only a bound on skew or a queued old frame.
    if not math.isfinite(captured_at) or not -2. <= now - captured_at <= 5.:
        raise FrameError("FALL_CAPTURE_TIME_NOT_FRESH")
    return captured_at, moving == "true"


@asynccontextmanager
async def lifespan(app):
    token = os.environ.get("FALL_API_TOKEN", "")
    if len(token) < 32 or any(char.isspace() for char in token) or not token.isascii():
        raise RuntimeError("FALL_API_TOKEN must contain at least 32 ASCII characters without whitespace")
    path = os.environ.get("FALL_MODEL_PATH", Path(__file__).with_name("yolov8n-pose.onnx"))
    app.state.service = FallService(PoseModel(path))
    app.state.authorization = "Bearer " + token
    app.state.receiving = asyncio.Lock()
    app.state.last_frame_rejection = {}
    cleanup = asyncio.create_task(app.state.service.expire())
    try:
        yield
    finally:
        cleanup.cancel()
        await asyncio.gather(cleanup, return_exceptions=True)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def frame_rejected(error):
    code = str(error)
    now = time.monotonic()
    last = app.state.last_frame_rejection
    if now - last.get(code, -math.inf) >= 15:
        LOGGER.warning("FALL_FRAME_REJECTED code=%s", code)
        last[code] = now
    return HTTPException(422, code)


@app.get("/health")
@app.get("/v1/fall/health")
def health():
    return {"state": "READY", "algorithm": ALGORITHM, "ground_people_version": 1,
            "observation_candidate_version": 1}


@app.post("/v1/fall/frame")
async def frame(request: Request):
    auth = request.headers.get("Authorization", "")
    if not auth.isascii() or not hmac.compare_digest(auth, app.state.authorization):
        raise HTTPException(401, "FALL_AUTH_REQUIRED")
    try:
        session = UUID(request.headers.get("X-Fall-Session", ""))
    except ValueError:
        raise HTTPException(422, "INVALID_FALL_SESSION") from None
    if request.headers.get("Content-Type", "").lower().split(";", 1)[0].strip() != "image/jpeg":
        raise HTTPException(415, "FALL_REQUIRES_JPEG")
    try:
        captured_at, camera_moving = frame_context(request.headers)
    except FrameError as error:
        raise frame_rejected(error) from None
    if app.state.receiving.locked():
        raise HTTPException(429, "FALL_BUSY")
    async with app.state.receiving:
        raw = bytearray()
        try:
            async with asyncio.timeout(2):
                async for chunk in request.stream():
                    if len(raw) + len(chunk) > MAX_FRAME_BYTES:
                        raise HTTPException(413, "FALL_FRAME_TOO_LARGE")
                    raw.extend(chunk)
        except TimeoutError:
            raise HTTPException(408, "FALL_FRAME_TIMEOUT") from None
        except ClientDisconnect:
            # A timed-out/mobile client can leave during upload. This is a
            # request interruption, not an inference crash or a traceback.
            raise HTTPException(499, "FALL_CLIENT_DISCONNECTED") from None
        try:
            value = await run_in_threadpool(app.state.service.observe, session, raw, time.monotonic(),
                                           captured_at, camera_moving)
        except FrameError as error:
            raise frame_rejected(error) from None
    return JSONResponse(value, headers={"Cache-Control": "no-store"})

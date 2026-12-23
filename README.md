# Go2 Visitor Assistant

Reception robot software for the Unitree Go2 EDU. ArcFace matches visitors against a local gallery. The assistant looks up the host in a YAML registry, asks for confirmation, and sends the destination to Nav2. It supports text input and voice through the Go2 speaker.

![ROS 2 Foxy](https://img.shields.io/badge/ROS%202-Foxy-22314E?logo=ros)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Unitree Go2 EDU](https://img.shields.io/badge/Robot-Unitree%20Go2%20EDU-black)

## Visitor flow

```mermaid
sequenceDiagram
    autonumber
    actor V as Visitor
    participant IO as Voice or text I/O
    participant A as Reception agent (RAI ReAct)
    participant R as Recognition service
    participant N as NavigationRuntime
    participant G as Go2 rosbridge + Nav2
    V->>IO: "Hello, I have a meeting"
    IO->>A: HumanMessage
    A->>R: identify_current_visitor
    R-->>A: status, person_id, best_score, vote_counts
    alt known face, listed in visitor_registry.yaml
        Note over A: IDLE to AWAITING_HOST_CONFIRMATION
        A->>A: get_visitor_profile(person_id)
        A->>IO: "You are Alice and Bob is your host, correct?"
        V->>IO: "Yes"
    else unknown, no_face, or visitor corrects the host
        Note over A: AWAITING_FALLBACK_INPUT
        A->>IO: "Who are you here to see?"
        V->>IO: "I am meeting Bob"
        A->>A: resolve_host_or_destination(text)
    end
    A->>IO: spoken_intro, e.g. "Please follow me"
    A->>N: navigate_to_destination(destination_id)
    N->>G: PoseStamped on /goal_pose
    Note over A: ESCORTING
    loop every 1 s until Nav2 reports a terminal status
        N->>R: follow_check (YOLOv8n on rear RealSense)
        R-->>N: present or missing
        opt missing for 5 s or longer
            N->>IO: "Please keep following me."
        end
    end
    G-->>N: /navigate_to_pose/_action/status = SUCCEEDED
    Note over A: AT_DESTINATION
    A->>IO: "Shall I head back to reception?"
    V->>IO: "Yes, thanks"
    A->>N: return_to_arrival_pose(farewell), background thread
    Note over A: COMPLETED, ready for the next visitor
```

## Highlights

- **Phase-gated tools.** The agent can call only 7 tools, and each one checks `AssistantSession.phase` (9 states, `IDLE` to `COMPLETED`/`FAILED`). A call in the wrong phase returns `{"error_code": "invalid_phase", "allowed_phases": [...]}`. So the model cannot navigate before identification has run, and cannot send the robot home before it has arrived.
- **One-shot face enrolment.** Each person needs one image. `enroll.py` makes four extra variants (horizontal flip, brightness ±20, 0.92 centre crop), embeds all five with InsightFace `buffalo_l` (ArcFace), and stores one L2-normalised centroid per person in a `.npz` gallery.
- **Burst voting at identification.** `identify.py` captures a burst of frames, embeds the largest face in each, and matches it to the centroids by cosine similarity. Each frame votes for its best match, ties go to the higher mean score, and the winner must clear `FACE_UNKNOWN_THRESHOLD`. Otherwise the result is `unknown`.
- **Host/destination resolver.** Free text is normalised and checked against host and destination aliases. One match resolves. Several matches return `ambiguous` with a candidate list. If nothing matches, a `difflib` fuzzy pass (ratio ≥ 0.78) offers up to 3 candidates. On load, the registry rejects duplicate aliases and any visitor who is missing from the gallery.
- **Escort follow-check.** While Nav2 runs, a rear-facing RealSense with YOLOv8n (person class, conf 0.35) checks every second that the visitor is still behind the robot. If they are missing for 5 s, the robot speaks a reminder. The reminders are three short lines the LLM writes once per destination and caches, with fixed fallback lines.
- **Voice mode on the robot's speaker.** OpenAI Realtime is used only for transcription (server VAD, `create_response: false`). Transcripts go to the same agent as text mode. Replies are synthesised with `gpt-4o-mini-tts` and played on the Go2 speaker over WebRTC. Transcripts that arrive while the speaker is busy, or within 0.35 s after it stops, are dropped, so the robot does not hear itself.

## Architecture

```mermaid
flowchart LR
    subgraph asst["Assistant runtime, Python 3.11"]
        IO["Text terminal, or<br/>OpenAI Realtime STT + TTS"]
        AG["ReceptionAgentRuntime<br/>RAI create_react_runnable<br/>7 phase-gated tools"]
        REG["VisitorRegistry +<br/>DestinationCatalog (YAML)"]
        NAV["NavigationRuntime<br/>roslibpy"]
    end
    subgraph rec["Recognition service, system Python + CUDA"]
        WS["ws_service<br/>ws://127.0.0.1:8765"]
        FACE["InsightFace buffalo_l<br/>ArcFace gallery match"]
        YOLO["YOLOv8n person detector"]
    end
    CAM1["RealSense or<br/>Go2 front camera"] --> FACE
    CAM2["Rear RealSense"] --> YOLO
    subgraph go2["Unitree Go2, ROS 2 Foxy"]
        RB["rosbridge_websocket :9090"]
        N2["Nav2 navigate_to_pose"]
    end
    SPK["Go2 speaker (WebRTC)"]

    IO -- user text --> AG
    AG --> REG
    AG -- identify_current_visitor --> WS
    NAV -- follow_check --> WS
    WS --> FACE
    WS --> YOLO
    AG -- navigate_to_destination --> NAV
    NAV -- "/goal_pose PoseStamped" --> RB --> N2
    N2 -- "/navigate_to_pose/_action/status" --> RB --> NAV
    AG -- reply --> IO --> SPK
```

The system runs as two processes. The **assistant** runs in a Python 3.11 venv with LangChain, RAI and OpenAI. The **recognition service** runs in the system Python that has CUDA and `pyrealsense2`. The launch scripts start the recognition service automatically when `RECOGNITION_WS_HOST` is local and port 8765 is free. The two processes exchange one JSON request per call (`{"op": "identify_current_visitor" | "follow_check"}`). Set `RECOGNITION_TRANSPORT=local` to load recognition in-process instead. Navigation publishes one goal and waits on `action_msgs/GoalStatusArray` until it reports `SUCCEEDED`, `CANCELED` or `ABORTED`, or until `NAVIGATION_TIMEOUT_S` runs out. If you choose `FACE_CAPTURE_SOURCE=unitree_front`, the robot sits, grabs the burst from the Go2 front camera through `unitree_sdk2py`, then stands up again.

### Tool phase gating

| Tool | Allowed in | Phase after |
|---|---|---|
| `identify_current_visitor` | IDLE, AWAITING_HOST_CONFIRMATION, AWAITING_FALLBACK_INPUT | AWAITING_HOST_CONFIRMATION (known), AWAITING_FALLBACK_INPUT (unknown / no face / not in registry), FAILED (error) |
| `get_visitor_profile` | AWAITING_HOST_CONFIRMATION | unchanged; sets host and destination |
| `resolve_host_or_destination` | AWAITING_HOST_CONFIRMATION, AWAITING_FALLBACK_INPUT | AWAITING_FALLBACK_INPUT |
| `navigate_to_destination` | AWAITING_HOST_CONFIRMATION, AWAITING_FALLBACK_INPUT | ESCORTING, then AT_DESTINATION or FAILED |
| `return_to_arrival_pose` | AT_DESTINATION | RETURNING (in a background thread), then COMPLETED |
| `get_session_context`, `end_session` | any | unchanged / COMPLETED |

## Hardware & software

- **Robot:** Unitree Go2 EDU running ROS 2 Foxy, with Nav2 and localisation running (see [go2-slam-nav2](https://github.com/Unitree-Go2-Physical-AI-Integration/go2-slam-nav2)).
- **Cameras:** Intel RealSense (`pyrealsense2`) or the Go2 front camera for faces. A rear-facing RealSense for the follow-check.
- **Compute:** an NVIDIA GPU with CUDA. The embedder requires `CUDAExecutionProvider` and has no CPU fallback. The notes in `requirements-recognition.txt` cover Jetson/aarch64.
- **Libraries:** RAI (RobotecAI), LangChain/LangGraph, `langchain-openai`, `roslibpy`, InsightFace, ONNX Runtime GPU, Ultralytics, OpenCV, `websockets`, `sounddevice`.
- **Voice:** OpenAI Realtime (`gpt-realtime-mini`, transcription `gpt-4o-mini-transcribe`), `gpt-4o-mini-tts`, and the Go2 speaker backend from [go2-react-controller](https://github.com/Unitree-Go2-Physical-AI-Integration/go2-react-controller).

## Quick start

```bash
# 1. On the Go2 (ROS 2 Foxy, Nav2 running): expose topics over rosbridge on :9090
./scripts/start_rosbridge_nav.sh

# 2. Assistant runtime
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/RobotecAI/rai ../rai-main      # or set RAI_CORE_SRC=<path>/src/rai_core
cp .env.example .env                                        # set OPENAI_API_KEY and ROSBRIDGE_HOST=<ROBOT_IP>

# 3. Recognition runtime (system Python with CUDA and pyrealsense2)
/usr/bin/python3 -m pip install --user -r requirements-recognition.txt

# 4. Enrol: one photo per person, folder name = person_id
mkdir -p data/enrolled_images/alice && cp <photo>.jpg data/enrolled_images/alice/
./scripts/run_enroll.sh --images-dir data/enrolled_images --gallery-out data/gallery/gallery_arcface.npz

# 5. Edit config/visitor_registry.yaml (person_ids must exist in the gallery)
#    and config/nav_destinations.yaml (poses in the map frame), then:
./scripts/run_identify.sh --gallery data/gallery/gallery_arcface.npz   # optional camera check
./scripts/run_assistant_text.sh                                        # or ./scripts/run_assistant_voice.sh
```

Voice mode also needs `GO2_IP` (Unitree default `192.168.123.161`), `VOICE_INPUT_DEVICE`, and `UNITREE_GO2_CONTROLLER_SRC` / `UNITREE_GO2_CONTROLLER_SITE_PACKAGES` set to a go2-react-controller checkout and its venv.

## Configuration

Defaults below are from `config.py`. Where `.env.example` sets a different demo value, it is shown in brackets.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_MODEL` | `gpt-4o-mini` | Agent LLM (temperature 0.2) |
| `ROSBRIDGE_HOST` / `ROSBRIDGE_PORT` | `127.0.0.1` / `9090` | rosbridge endpoint |
| `NAV_STATUS_TOPIC` | `/navigate_to_pose/_action/status` | Nav2 goal status |
| `NAVIGATION_TIMEOUT_S` | `180` [`300`] | Escort timeout |
| `RECOGNITION_TRANSPORT` | `remote` | `remote` (WebSocket) or `local` (in-process) |
| `RECOGNITION_WS_PORT` / `RECOGNITION_WS_TIMEOUT_S` | `8765` / `30` | Recognition service |
| `FACE_CAPTURE_SOURCE` | `realsense` | `realsense` or `unitree_front` |
| `FACE_UNKNOWN_THRESHOLD` | `0.42` [`0.30`] | Min cosine similarity to accept a match |
| `FACE_BURST_FRAMES` | `5` [`2`] | Frames voted per identification |
| `FACE_DET_WIDTH` / `FACE_DET_HEIGHT` | `640` / `640` | InsightFace detector input size |
| `FOLLOW_VERIFY_ENABLED` | `true` | YOLO follow-check during escort |
| `FOLLOW_PERSON_MODEL_PATH` | `yolov8n.pt` | Ultralytics weights |
| `FOLLOW_PERSON_CONFIDENCE` | `0.35` | Person detection threshold |
| `FOLLOW_CHECK_INTERVAL_S` / `FOLLOW_MISSING_TIMEOUT_S` / `FOLLOW_WARNING_INTERVAL_S` | `1.0` / `5.0` / `5.0` | Follow-check timing |
| `VOICE_VAD_THRESHOLD` / `VOICE_SILENCE_DURATION_MS` | `0.5` / `150` | Realtime server VAD |
| `VOICE_NAME` / `GO2_SPEAKER_VOLUME` | `alloy` [`shimmer`] / `8` | TTS voice and speaker volume (0–10) |

## Repository layout

```text
config/              nav_destinations.yaml, visitor_registry.yaml, rosbridge topic allow-lists
data/                enrolled_images/<person_id>/ and gallery/ (git-ignored, local only)
scripts/             launchers: assistant (text/voice), recognition service, enrol, identify, rosbridge
src/go2_visitor_assistant/
  assistant/         ReAct agent + tools (runtime.py), text loop, voice runtime
  domain/            SessionPhase, AssistantSession, result dataclasses
  infra/             rosbridge connector (roslibpy)
  recognition/       embedder, enrolment, identification, cameras, follow verifier, WS service
  tools/             navigation runtime, recognition client, YAML registry and resolver
```

## Limitations & next steps

- The `GoalStatusArray` handler reads the newest entry and does not match goal IDs. It assumes one goal at a time. The next step is a proper `NavigateToPose` action client.
- The rule "confirm the host before navigating" is enforced by the prompt, not by code. `navigate_to_destination` is allowed in `AWAITING_HOST_CONFIRMATION`.
- Face recognition needs CUDA and has no liveness or anti-spoofing check. Each person is one centroid built from one photo.
- `ARRIVAL_CONFIRM_TIMEOUT_S`, `FALLBACK_INPUT_TIMEOUT_S` and `POST_ARRIVAL_TIMEOUT_S` are loaded but not used yet. Nothing sends the agent's `<<timeout>>` input automatically.
- Destinations are fixed map-frame poses. Mapping and localisation live in the SLAM/Nav2 repo.
- Biometric data stays local: `data/enrolled_images/` and `data/gallery/` are git-ignored.

## Related projects

- [go2-slam-nav2](https://github.com/Unitree-Go2-Physical-AI-Integration/go2-slam-nav2): real-robot SLAM Toolbox + AMCL + Nav2, which this project sends goals to
- [go2-voice-nav](https://github.com/Unitree-Go2-Physical-AI-Integration/go2-voice-nav): voice commands to Nav2 goals over rosbridge
- [go2-react-controller](https://github.com/Unitree-Go2-Physical-AI-Integration/go2-react-controller): RAI ReAct agent with Unitree SDK tools, which provides the speaker backend
- [go2-gazebo-slam](https://github.com/Unitree-Go2-Physical-AI-Integration/go2-gazebo-slam) and [go2-scratch-bridge](https://github.com/Unitree-Go2-Physical-AI-Integration/go2-scratch-bridge)
- Write-ups: [SLAM mapping with the Go2 EDU](https://medium.com/@sahaseashangalle/from-simulation-to-reality-slam-based-mapping-with-the-unitree-go2-edu-3d77af8b30df) and [Nav2 navigation and AI agent control](https://medium.com/@sahaseashangalle/from-mapping-to-movement-nav2-navigation-and-ai-agent-control-on-the-unitree-go2-edu-e37041259d08)

## Credits

Built by Sahas Eashan during the Robotics Engineering internship at WSO2 (now Choreo Labs), 2025–26.

## License

Apache-2.0, see [LICENSE](LICENSE). YOLOv8 weights are distributed by Ultralytics under AGPL-3.0, and the InsightFace `buffalo_l` models carry their own non-commercial terms.

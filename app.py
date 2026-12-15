from flask import Flask, render_template, redirect, url_for, request, flash, Response, abort, session, g, jsonify, send_from_directory
from config import Config
from pathlib import Path
from models import db, User, FriendRequest, Recording, ConsentRequest, CameraTestEvent
from flask_login import LoginManager, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import os
import cv2
import time
import subprocess
import uuid
from werkzeug.utils import secure_filename
from functools import wraps
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired

# --- active recordings -------------------------------------------------
# key = user_id   •   value = { "recorder": VideoRecorder , "raw_fp": path }
ACTIVE_RECS = {}
recording = False
recorder = None

def convert_video(input_path, output_path):
    cmd = [
        "ffmpeg", "-y",                # ‑y = overwrite
        "-i", input_path,
        "-c:v", "libx264", "-preset", "veryfast",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        output_path
    ]
    subprocess.run(cmd, check=True)



# Import face processing function, known encodings, and VideoRecorder from your module.
from face_processing import process_frame, KNOWN_ENCODINGS, VideoRecorder, _graceful_recorder_close, FPS_FOR_PIPE, PIPE_WIDTH, PIPE_HEIGHT

app = Flask(__name__)
app.config.from_object(Config)
db.init_app(app)

from flask_migrate import Migrate
migrate = Migrate(app, db)

login_manager = LoginManager(app)
login_manager.login_view = "login"

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

@login_manager.unauthorized_handler
def unauthorized_callback():
    return redirect(url_for('login'))

# Ensure persistent media directories exist on every container start.
app.config["DATA_DIR"].mkdir(parents=True, exist_ok=True)
app.config["KNOWN_FACES_DIR"].mkdir(parents=True, exist_ok=True)
app.config["RECORDINGS_DIR"].mkdir(parents=True, exist_ok=True)

# Preserve legacy template URLs while storing recordings on the persistent disk.
static_recordings = os.path.join(app.root_path, "static", "recordings")
if not os.path.exists(static_recordings):
    try:
        os.symlink(str(app.config["RECORDINGS_DIR"]), static_recordings)
    except OSError:
        pass

with app.app_context():
    db.create_all()
from datetime import datetime
import pytz

@app.template_filter('local_time')
def local_time_filter(utc_dt):
    # Convert a UTC datetime to local time. Adjust the timezone as needed.
    local_tz = pytz.timezone("America/New_York")  # Change to your local timezone.
    return utc_dt.replace(tzinfo=pytz.utc).astimezone(local_tz).strftime('%Y-%m-%d %H:%M:%S')
# ----------------------------------------------------------------------
# 1)  put this helper near the top of the file (after the imports)
# ----------------------------------------------------------------------
def get_live_dimensions(source):
    """Return (width, height, fps) depending on which camera is active."""
    if source == "webcam":
        cap = cv2.VideoCapture(0)
        ok, w, h, fps = (
            cap.isOpened(),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            cap.get(cv2.CAP_PROP_FPS) or 30,
        )
        cap.release()
        if not ok:
            raise RuntimeError("Web‑cam not available.")
        return w, h, fps
    else:                                # hololens → 640 × 360 @ 30 FPS
        return 640, 360, 30

# --- Signup Route ---
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Create a standard account; biometric enrollment is disabled in the free prototype."""
    if request.method == 'POST':
        name = (request.form.get('name') or '').strip()
        email = (request.form.get('email') or '').strip().lower()
        password = request.form.get('password') or ''
        account_type = request.form.get('account_type', 'public')

        if not name or len(name) > 120:
            flash("Please enter a name (maximum 120 characters).")
            return redirect(url_for('signup'))
        if not email or len(email) > 120 or '@' not in email:
            flash("Please enter a valid email address.")
            return redirect(url_for('signup'))
        if len(password) < 8:
            flash("Your password must be at least 8 characters long.")
            return redirect(url_for('signup'))
        if account_type not in ('public', 'private'):
            flash("Please choose a valid account type.")
            return redirect(url_for('signup'))
        if User.query.filter_by(email=email).first():
            flash("Email already registered. Please log in or use a different email.")
            return redirect(url_for('signup'))

        new_user = User(
            name=name,
            email=email,
            password_hash=generate_password_hash(
                password, method='pbkdf2:sha256', salt_length=16
            ),
            reference_media=None,
            face_encoding=None,
            is_public_account=(account_type == 'public')
        )
        try:
            db.session.add(new_user)
            db.session.commit()
        except Exception:
            db.session.rollback()
            app.logger.exception("Account registration failed.")
            flash("We couldn't create your account right now. Please try again.")
            return redirect(url_for('signup'))

        flash("Account created successfully. Please log in.")
        return redirect(url_for('login'))
    return render_template('signup.html')





# --- Login Route ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            return redirect(url_for('dashboard'))
        flash("Invalid credentials.")
    return render_template('login.html')

# --- Logout Route ---
@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# --- Dashboard Route ---
@app.route('/')
@login_required
def dashboard():
    pending_count = ConsentRequest.query.filter_by(
        recipient_id=current_user.id, status='pending'
    ).count()
    return render_template('dashboard.html',
                           user=current_user,
                           pending_consents=pending_count)


# --- Recordings Page ---
@app.route('/recordings')
@login_required
def recordings():
    # Query Recording model, not list of strings
    recs = Recording.query.filter_by(user_id=current_user.id)\
                         .order_by(Recording.timestamp.desc())\
                         .all()
    return render_template('recordings.html', recordings=recs)



# --- Global Variables for Recording ---


# --- Start Recording Route ---
# ----------------------------------------------------------------------
# 2)  START‑RECORDING ROUTE – replace the body with this version
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
#  Start a new recording for the logged‑in user
# ----------------------------------------------------------------------
# --- Start Recording Route ---
# --- Start Recording Route ---
@app.route('/start_recording')
@login_required
def start_recording():
    global recording, recorder
    if not recording:
        # ensure output folder exists
        recordings_folder = str(app.config['RECORDINGS_DIR'])
        os.makedirs(recordings_folder, exist_ok=True)

        # use AVI + MJPG so ffmpeg can read it later
        filename = f"recording_{current_user.id}_{int(time.time())}.avi"
        filepath = os.path.join(recordings_folder, filename)

        # probe webcam for dims/fps
        cap_temp = cv2.VideoCapture(0)
        W = int(cap_temp.get(cv2.CAP_PROP_FRAME_WIDTH))  // 2
        H = int(cap_temp.get(cv2.CAP_PROP_FRAME_HEIGHT)) // 2
        FPS = cap_temp.get(cv2.CAP_PROP_FPS) or 30
        cap_temp.release()

        # MJPG in AVI container
        codec = cv2.VideoWriter_fourcc(*'MJPG')
        recorder = VideoRecorder(filepath, codec, FPS, (W, H))
        recorder.start()

        recording = True
        flash("Recording started.")
    else:
        flash("Already recording!")
    return redirect(url_for('live'))


# --- Stop Recording Route ---
@app.route('/stop_recording')
@login_required
def stop_recording():
    global recording, recorder
    if not recording or recorder is None:
        flash("No recording in progress.")
        return redirect(url_for('live'))

    # stop the background thread
    recorder.stop()
    recorder.join()

    # raw AVI on disk
    raw_fp = recorder.filename

    # convert to H.264‑MP4
    base, _    = os.path.splitext(raw_fp)
    out_fp     = f"{base}_converted.mp4"
    try:
        convert_video(raw_fp, out_fp)
        os.remove(raw_fp)

        # save to DB
        new_rec = Recording(
            user_id=current_user.id,
            filename=os.path.basename(out_fp),
            is_shared=False
        )
        db.session.add(new_rec)
        db.session.commit()
        flash("Recording saved!")
    except Exception as e:
        print("Conversion failed:", e)
        flash("Recording stopped, conversion failed.")

    # reset globals
    recorder  = None
    recording = False

    return redirect(url_for('recordings'))







# --- Generator for Video Feed ---
# def gen_frames(user_face_encodings):
#     HL_USER = "ayush"
#     HL_PWD = "password123"
#     HL_IP = "192.168.1.144"
#     hololens_stream=(f"http://{HL_USER}:{HL_PWD}@{HL_IP}/api/holographic/stream/live.mp4?olo=true&pv=true&mic=true&loopback=true")
#     cap_live = cv2.VideoCapture(hololens_stream,cv2.CAP_FFMPEG)
#     if not cap_live.isOpened():
#         print("Error: Unable to open camera")
#         return
#     frame_width = int(cap_live.get(cv2.CAP_PROP_FRAME_WIDTH))
#     frame_height = int(cap_live.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     while True:
#         ret, frame = cap_live.read()
#         if not ret:
#             break
#         processed_frame = process_frame(frame, user_face_encodings, scale_factor=0.5)
#         ret, buffer = cv2.imencode('.jpg', processed_frame)
#         if not ret:
#             continue
#         global recording, recorder
#         if recording and recorder:
#             rec_frame = cv2.resize(frame, (frame_width // 2, frame_height // 2))
#             cv2.putText(rec_frame, "REC", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
#             recorder.write(rec_frame)
#         yield (b'--frame\r\n'
#                b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
#     cap_live.release()
import subprocess, io, struct, numpy as np

def open_holo_stream():
    # Credentials and the device address must be configured as Render secrets.
    HL_USER = app.config.get("HOLOLENS_USERNAME")
    HL_PWD = app.config.get("HOLOLENS_PASSWORD")
    HL_HOST = app.config.get("HOLOLENS_HOST")
    if not all((HL_USER, HL_PWD, HL_HOST)):
        raise RuntimeError(
            "HoloLens streaming is not configured. Set HOLOLENS_HOST, "
            "HOLOLENS_USERNAME, and HOLOLENS_PASSWORD in the environment."
        )
    url = (f"http://{HL_USER}:{HL_PWD}@{HL_HOST}"
           "/api/holographic/stream/live.mp4?pv=true&loopback=true")
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error",  # or "fatal"
        "-i", url,
        "-vf", f"fps={FPS_FOR_PIPE},scale={PIPE_WIDTH}:{PIPE_HEIGHT}",   #  ← changed
        "-c:v", "mjpeg", "-qscale:v", "4",
        "-f", "image2pipe", "-"
]

    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0)
# ─── top of file, *below* your HL_USER / HL_PWD / HL_IP constants ──────────────
VIDEO_SOURCE_DEFAULT = "webcam"               # fallback

def get_video_source():
    # Source is stored in session so one user’s choice
    # doesn’t affect another’s.
    return session.get("video_source", VIDEO_SOURCE_DEFAULT)

def set_video_source(src):
    session["video_source"] = src
# ───────────────────────────────────────────────────────────────────────────────

# ---------------------------------------------------------------
#   generator: gen_frames
#   ─ streams MJPEG from webcam ❶ or HoloLens ❷
# ---------------------------------------------------------------
def gen_frames(user_face_encodings, source):
    """
    Yield Motion‑JPEG frames for streaming, and write raw frames
    into recorder when recording==True.

    Parameters
    ----------
    user_face_encodings : list
        All encodings (current user + friends) to leave unblurred.
    source : str
        "webcam"  → use local camera index 0  
        "hololens"→ pull frames from the HoloLens Device‑Portal via open_holo_stream()
    """
    global recording, recorder

    # ────────────────────────────── ❶ webcam ──────────────────────────────
    if source == "webcam":
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌  Webcam not available")
            return

        def grab():
            ok, frm = cap.read()
            return frm if ok else None

    # ────────────────────────────── ❷ hololens ────────────────────────────
    else:
        ff = open_holo_stream()   # you must have defined open_holo_stream() above

        def grab():
            # read one JPEG from ffmpeg stdout
            buf = bytearray()
            while True:
                b = ff.stdout.read(1)
                if not b:
                    return None            # stream ended
                buf.append(b[0])
                if len(buf) > 1 and buf[-2:] == b"\xff\xd9":
                    break                  # end‑of‑JPEG
            return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)

    # ─────────────────────────── main streaming loop ─────────────────────
    while True:
        frame = grab()
        if frame is None:
            break                          # EOF or error → exit

        # 1) face processing & blurring
        processed = process_frame(frame, user_face_encodings)

        # 2) record if requested (use the raw frame, not the blurred one)
        if recording and recorder:
            # downscale to recorder.resolution
            rec_frame = cv2.resize(frame, recorder.resolution)
            recorder.write(rec_frame)

        # 3) encode to JPEG for MJPEG stream
        ok, jpeg = cv2.imencode(".jpg", processed)
        if not ok:
            continue                      # skip bad frame

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            jpeg.tobytes() +
            b"\r\n"
        )

    # ───────────────────────────── clean‑up ───────────────────────────────
    if source == "webcam":
        cap.release()
    else:
        ff.terminate()




@app.route('/video_feed')
@login_required
def video_feed():
    # decide once, *inside* the request‑context
    source = session.get("video_source", VIDEO_SOURCE_DEFAULT)  # "webcam" or "hololens"

    # build encodings, etc. (unchanged)
    known_encs = current_user.get_all_known_encodings() or KNOWN_ENCODINGS

    # pass the chosen source into the generator
    return Response(
        gen_frames(known_encs, source),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/set_source/<src>')
@login_required
def set_source(src):
    if src not in ("webcam", "hololens"):
        abort(400)
    set_video_source(src)
    flash(f"Video source switched to {src.title()}.")
    return redirect(url_for('live'))


# --- GitHub Pages API authentication and CORS --------------------------
API_ALLOWED_ORIGINS = {
    "https://unnzzz.github.io",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
}
api_serializer = None

@app.after_request
def add_api_cors_headers(response):
    origin = request.headers.get("Origin")
    if origin in API_ALLOWED_ORIGINS and request.path.startswith("/api/"):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
        response.headers["Access-Control-Max-Age"] = "600"
        response.headers["Vary"] = "Origin"
    return response


def api_token_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        header = request.headers.get("Authorization", "")
        token = header[7:].strip() if header.startswith("Bearer ") else ""
        try:
            payload = URLSafeTimedSerializer(app.config["SECRET_KEY"], salt="frame-api-v1").loads(token, max_age=28800)
            user = db.session.get(User, int(payload["uid"]))
        except (BadSignature, SignatureExpired, KeyError, TypeError, ValueError):
            user = None
        if user is None:
            return jsonify({"error": "Authentication required. Sign in again."}), 401
        g.api_user = user
        return view(*args, **kwargs)
    return wrapped


@app.post("/api/auth/login")
def api_login():
    payload = request.get_json(silent=True) or {}
    email = (payload.get("email") or "").strip().lower()
    password = payload.get("password") or ""
    user = User.query.filter_by(email=email).first()
    if not user or not check_password_hash(user.password_hash or "", password):
        return jsonify({"error": "Email or password is incorrect."}), 401
    token = URLSafeTimedSerializer(app.config["SECRET_KEY"], salt="frame-api-v1").dumps({"uid": user.id})
    return jsonify({
        "token": token,
        "expires_in": 28800,
        "user": {"id": user.id, "name": user.name, "email": user.email, "is_public": bool(user.is_public_account)}
    })


@app.post("/api/auth/register")
def api_register():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    email = (payload.get("email") or "").strip().lower()
    password = payload.get("password") or ""
    visibility = payload.get("visibility", "public")
    if not name or len(name) > 120 or "@" not in email or len(email) > 120 or len(password) < 8:
        return jsonify({"error": "Enter a name, valid email, and password with at least 8 characters."}), 400
    if visibility not in ("public", "private"):
        return jsonify({"error": "Invalid account visibility."}), 400
    if User.query.filter_by(email=email).first():
        return jsonify({"error": "An account with this email already exists."}), 409
    user = User(name=name, email=email, password_hash=generate_password_hash(password, method="pbkdf2:sha256", salt_length=16), is_public_account=(visibility == "public"))
    db.session.add(user)
    db.session.commit()
    token = URLSafeTimedSerializer(app.config["SECRET_KEY"], salt="frame-api-v1").dumps({"uid": user.id})
    return jsonify({"token": token, "expires_in": 28800, "user": {"id": user.id, "name": user.name, "email": user.email, "is_public": bool(user.is_public_account)}}), 201


@app.get("/api/auth/me")
@api_token_required
def api_me():
    user = g.api_user
    return jsonify({"user": {"id": user.id, "name": user.name, "email": user.email, "is_public": bool(user.is_public_account)}})


@app.get("/api/friends")
@api_token_required
def api_friends():
    friends = g.api_user.get_friends()
    return jsonify({"friends": [{"id": friend.id, "name": friend.name, "email": friend.email} for friend in friends]})



@app.get("/api/friend-requests")
@api_token_required
def api_friend_requests():
    user = g.api_user
    incoming = FriendRequest.query.filter_by(receiver_id=user.id, status="pending").all()
    outgoing = FriendRequest.query.filter_by(sender_id=user.id, status="pending").all()
    return jsonify({
        "incoming": [{"id": item.id, "name": item.sender.name, "email": item.sender.email} for item in incoming],
        "outgoing": [{"id": item.id, "name": item.receiver.name, "email": item.receiver.email} for item in outgoing]
    })


@app.post("/api/friend-requests")
@api_token_required
def api_send_friend_request():
    payload = request.get_json(silent=True) or {}
    email = (payload.get("email") or "").strip().lower()
    target = User.query.filter_by(email=email).first()
    user = g.api_user
    if not target or target.id == user.id:
        return jsonify({"error": "Enter the email of an existing different Frame user."}), 400
    if target in user.get_friends():
        return jsonify({"error": "You are already connected."}), 409
    existing = FriendRequest.query.filter(
        FriendRequest.status == "pending",
        ((FriendRequest.sender_id == user.id) & (FriendRequest.receiver_id == target.id)) |
        ((FriendRequest.sender_id == target.id) & (FriendRequest.receiver_id == user.id))
    ).first()
    if existing:
        return jsonify({"error": "A pending request already exists between these accounts."}), 409
    item = FriendRequest(sender_id=user.id, receiver_id=target.id, status="pending")
    db.session.add(item)
    db.session.commit()
    return jsonify({"status": "pending", "request_id": item.id}), 201


@app.post("/api/friend-requests/<int:request_id>/respond")
@api_token_required
def api_respond_friend_request(request_id):
    payload = request.get_json(silent=True) or {}
    decision = payload.get("decision")
    if decision not in ("accepted", "rejected"):
        return jsonify({"error": "Decision must be accepted or rejected."}), 400
    item = FriendRequest.query.get_or_404(request_id)
    if item.receiver_id != g.api_user.id:
        return jsonify({"error": "Only the recipient can respond."}), 403
    if item.status != "pending":
        return jsonify({"error": "This request has already been answered."}), 409
    item.status = decision
    db.session.commit()
    return jsonify({"status": item.status})



@app.post("/api/recordings/upload")
@api_token_required
def api_upload_recording():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Choose a recording file to upload."}), 400
    extension = Path(secure_filename(uploaded.filename)).suffix.lower()
    if extension not in (".webm", ".mp4", ".mov", ".m4v"):
        return jsonify({"error": "Upload a WebM, MP4, MOV or M4V video."}), 400
    user_dir = Path(app.config["RECORDINGS_DIR"]) / str(g.api_user.id)
    user_dir.mkdir(parents=True, exist_ok=True)
    stored_name = uuid.uuid4().hex + extension
    uploaded.save(user_dir / stored_name)
    item = Recording(user_id=g.api_user.id, filename=stored_name, consent_status="private", is_shared=False)
    db.session.add(item)
    db.session.commit()
    return jsonify({"recording": {"id": item.id, "filename": item.filename, "consent_status": item.consent_status, "is_shared": False}, "storage": "temporary"}), 201


@app.get("/api/recordings/<int:recording_id>/media")
@api_token_required
def api_recording_media(recording_id):
    item = Recording.query.get_or_404(recording_id)
    is_owner = item.user_id == g.api_user.id
    is_approved_shared = item.is_shared and item.consent_status == "approved"
    if not is_owner and not is_approved_shared:
        return jsonify({"error": "This recording is private until all required people approve."}), 403
    safe_name = secure_filename(item.filename)
    user_dir = Path(app.config["RECORDINGS_DIR"]) / str(item.user_id)
    media_dir = user_dir if (user_dir / safe_name).is_file() else Path(app.config["RECORDINGS_DIR"])
    return send_from_directory(media_dir, safe_name, as_attachment=False, conditional=True)


@app.get("/api/recordings")
@api_token_required
def api_recordings():
    items = Recording.query.filter_by(user_id=g.api_user.id).order_by(Recording.timestamp.desc()).all()
    return jsonify({"recordings": [{
        "id": item.id, "filename": item.filename, "timestamp": item.timestamp.isoformat() if item.timestamp else None,
        "consent_status": item.consent_status, "is_shared": bool(item.is_shared)
    } for item in items]})



@app.get("/api/feed")
@api_token_required
def api_feed():
    items = Recording.query.filter_by(is_shared=True, consent_status="approved").order_by(Recording.timestamp.desc()).limit(100).all()
    return jsonify({"feed": [{
        "id": item.id, "filename": item.filename,
        "owner": item.user.name if item.user else "Frame member",
        "timestamp": item.timestamp.isoformat() if item.timestamp else None
    } for item in items]})


@app.post("/api/recordings/<int:recording_id>/request-consent")
@api_token_required
def api_request_recording_consent(recording_id):
    payload = request.get_json(silent=True) or {}
    recipient_ids = payload.get("recipient_ids") or []
    recording_item = Recording.query.get_or_404(recording_id)
    if recording_item.user_id != g.api_user.id:
        return jsonify({"error": "Only the recording owner can request consent."}), 403
    if not isinstance(recipient_ids, list) or not recipient_ids:
        return jsonify({"error": "Choose at least one connected person."}), 400
    friend_ids = {friend.id for friend in g.api_user.get_friends()}
    if any(not isinstance(value, int) or value not in friend_ids for value in recipient_ids):
        return jsonify({"error": "Consent can only be requested from accepted connections."}), 400
    created = 0
    for recipient_id in set(recipient_ids):
        existing = ConsentRequest.query.filter_by(recording_id=recording_item.id, recipient_id=recipient_id).first()
        if existing:
            continue
        db.session.add(ConsentRequest(recording_id=recording_item.id, requester_id=g.api_user.id, recipient_id=recipient_id, status="pending"))
        created += 1
    recording_item.is_shared = False
    recording_item.consent_status = "pending"
    db.session.commit()
    return jsonify({"status": "pending", "requests_created": created}), 201


@app.get("/api/consents")
@api_token_required
def api_consents():
    user = g.api_user
    items = ConsentRequest.query.filter(
        (ConsentRequest.recipient_id == user.id) | (ConsentRequest.requester_id == user.id)
    ).order_by(ConsentRequest.timestamp.desc()).limit(100).all()
    return jsonify({"consents": [{
        "id": item.id, "status": item.status, "recording_id": item.recording_id,
        "recording": item.recording.filename if item.recording else None,
        "requester": item.requester.name if item.requester else None,
        "recipient": item.recipient.name if item.recipient else None,
        "is_recipient": item.recipient_id == user.id,
        "timestamp": item.timestamp.isoformat() if item.timestamp else None
    } for item in items]})


@app.post("/api/consents/<int:consent_id>/respond")
@api_token_required
def api_respond_consent(consent_id):
    payload = request.get_json(silent=True) or {}
    decision = payload.get("decision")
    if decision not in ("approved", "denied"):
        return jsonify({"error": "Decision must be approved or denied."}), 400
    item = ConsentRequest.query.get_or_404(consent_id)
    if item.recipient_id != g.api_user.id:
        return jsonify({"error": "Only the intended recipient can respond."}), 403
    if item.status != "pending":
        return jsonify({"error": "This request has already been answered."}), 409
    item.status = decision
    recording_item = item.recording
    all_requests = recording_item.consent_requests
    if any(req.status == "denied" for req in all_requests):
        recording_item.consent_status = "denied"
        recording_item.is_shared = False
    elif all(req.status == "approved" for req in all_requests):
        recording_item.consent_status = "approved"
        recording_item.is_shared = True
    db.session.commit()
    return jsonify({"status": item.status, "recording_shared": bool(recording_item.is_shared)})


@app.post("/api/camera-test-events")
@api_token_required
def camera_test_events():
    """Store audit-only local recognition events; never accept face embeddings."""
    payload = request.get_json(silent=True) or {}
    event_type = payload.get("event_type")
    source = payload.get("source")
    label = (payload.get("label") or "").strip()
    confidence = payload.get("confidence")
    if event_type not in ("potential_match", "consent_requested", "unknown_face"):
        return jsonify({"error": "Unsupported event type."}), 400
    if source not in ("webcam", "hololens"):
        return jsonify({"error": "Unsupported camera source."}), 400
    if len(label) > 120:
        return jsonify({"error": "Label is too long."}), 400
    try:
        confidence = float(confidence) if confidence is not None else None
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid confidence value."}), 400
    if confidence is not None and not 0 <= confidence <= 1:
        return jsonify({"error": "Confidence must be between 0 and 1."}), 400
    event = CameraTestEvent(user_id=g.api_user.id, event_type=event_type, source=source, label=label or None, confidence=confidence)
    db.session.add(event)
    db.session.commit()
    return jsonify({"status": "recorded", "event_id": event.id, "notice": "Audit event only; it does not grant consent or authorize sharing."}), 201



@app.route('/live')
@login_required
def live():
    return render_template('live.html')


# --- Send Friend Request ---
@app.route('/send_friend_request', methods=['GET', 'POST'])
@login_required
def send_friend_request():
    if request.method == 'POST':
        # For simplicity, we'll ask for the friend's email.
        friend_email = request.form.get('friend_email')
        friend = User.query.filter_by(email=friend_email).first()
        if not friend:
            flash("No user found with that email.")
            return redirect(url_for('send_friend_request'))
        # Check if already friends.
        if friend in current_user.friends:
            flash("You are already friends with that user.")
            return redirect(url_for('dashboard'))
        # Check if a pending request already exists.
        existing_request = FriendRequest.query.filter_by(sender_id=current_user.id, receiver_id=friend.id, status='pending').first()
        if existing_request:
            flash("Friend request already sent.")
            return redirect(url_for('dashboard'))
        # Create a new friend request.
        new_request = FriendRequest(sender_id=current_user.id, receiver_id=friend.id)
        db.session.add(new_request)
        db.session.commit()
        flash("Friend request sent.")
        return redirect(url_for('dashboard'))
    return render_template('send_friend_request.html')


# --- View Incoming Friend Requests ---
@app.route('/friend_requests')
@login_required
def friend_requests():
    requests = FriendRequest.query.filter_by(receiver_id=current_user.id, status='pending').all()
    return render_template('friend_requests.html', requests=requests)



# --- Accept Friend Request ---
@app.route('/accept_friend_request/<int:request_id>')
@login_required
def accept_friend_request(request_id):
    friend_request = FriendRequest.query.get(request_id)
    if friend_request and friend_request.receiver_id == current_user.id:
        friend_request.status = 'accepted'
        sender = User.query.get(friend_request.sender_id)
        # Add each other as friends mutually if not already added.
        if sender not in current_user.friends:
            current_user.friends.append(sender)
        if current_user not in sender.friends:
            sender.friends.append(current_user)
        db.session.commit()
        flash("Friend request accepted.")
    else:
        flash("Friend request not found or unauthorized.")
    return redirect(url_for('friend_requests'))



# --- Reject Friend Request ---
@app.route('/reject_friend_request/<int:request_id>')
@login_required
def reject_friend_request(request_id):
    friend_request = FriendRequest.query.get(request_id)
    if friend_request and friend_request.receiver_id == current_user.id:
        friend_request.status = 'rejected'
        db.session.commit()
        flash("Friend request rejected.")
    else:
        flash("Friend request not found or invalid.")
    return redirect(url_for('friend_requests'))

@app.route('/friends')
@login_required
def friends():
    # current_user.friends comes from the many-to-many relationship in your User model.
    return render_template('friends.html', friends=current_user.friends)


from flask import send_from_directory

@app.route('/user_faces/<path:filename>')
@login_required
def user_faces(filename):
    # Build the full path to the user's folder.
    user_folder = os.path.join(str(app.config['KNOWN_FACES_DIR']), current_user.email)
    return send_from_directory(user_folder, filename)

@app.route('/my_faces')
@login_required
def my_faces():
    user_folder = os.path.join(str(app.config['KNOWN_FACES_DIR']), current_user.email)
    if os.path.exists(user_folder):
        photos = [f for f in os.listdir(user_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    else:
        photos = []
    return render_template('my_faces.html', photos=photos)

from face_processing import detect_friends_in_recording

@app.route('/share_recording/<int:rec_id>')
@login_required
def share_recording(rec_id):
    rec = Recording.query.get_or_404(rec_id)
    if rec.user_id != current_user.id:
        abort(403)

    # 1) Who are your friends?
    friends = current_user.get_friends()
    print("🔍 Friends list:", [u.email for u in friends])

    # 2) Build the dict of encodings
    friend_encs = {u.id: u.face_encoding for u in friends if u.face_encoding is not None}
    print("🔍 Friend encodings keys:", list(friend_encs.keys()))

    # 3) Path to the video
    path = os.path.join(str(app.config['RECORDINGS_DIR']), rec.filename)
    print("🔍 Recording path:", path)

    # 4) Run detection
    present_ids = detect_friends_in_recording(path, friend_encs)
    print("🔍 Detected friend IDs in video:", present_ids)

    # 5) Create ConsentRequest rows
    for fid in present_ids:
        exists = ConsentRequest.query.filter_by(recording_id=rec.id, recipient_id=fid).first()
        print(f"   - Friend {fid} already has request? {bool(exists)}")
        if not exists:
            cr = ConsentRequest(
                recording_id=rec.id,
                requester_id=current_user.id,
                recipient_id=fid
            )
            db.session.add(cr)

    # 6) If no friends found, auto‑share
    if not present_ids:
        print("⚠️  No friends detected, auto‑sharing")
        rec.consent_status = 'approved'
        rec.is_shared     = True

    db.session.commit()
    flash(f"Consent requested from {len(present_ids)} friend(s).")
    return redirect(url_for('consent_requests'))







@app.route('/consent/<int:cr_id>', methods=['GET', 'POST'])
@login_required
def consent(cr_id):
    cr = ConsentRequest.query.get_or_404(cr_id)
    # only the intended recipient may respond
    if cr.recipient_id != current_user.id:
        abort(403)

    if request.method == 'POST':
        choice = request.form['consent']  # 'approved' or 'denied'
        cr.status = choice
        db.session.commit()
        flash("Your choice has been recorded.")

        # Now check if ALL requests for this recording are approved
        rec = Recording.query.get(cr.recording_id)
        pending = ConsentRequest.query.filter_by(
            recording_id=rec.id, status='pending'
        ).count()
        denied  = ConsentRequest.query.filter_by(
            recording_id=rec.id, status='denied'
        ).count()

        if pending == 0 and denied == 0:
            # everyone approved!
            rec.is_shared = True
            rec.consent_status = 'approved'
            db.session.commit()
            flash("All consents received—recording is now shared!")

        return redirect(url_for('consent_requests'))


    # GET: show the form
    return render_template('consent.html', consent_request=cr)

@app.route('/consents')
@login_required
def consent_requests():
    pending = ConsentRequest.query.filter_by(
        recipient_id=current_user.id, status='pending'
    ).all()
    return render_template('consents_list.html', requests=pending)


@app.route('/respond_consent/<int:cr_id>/<decision>')
@login_required
def respond_consent(cr_id, decision):
    cr = ConsentRequest.query.get_or_404(cr_id)
    if cr.recipient_id != current_user.id:
        abort(403)
    if decision not in ('approve','deny'):
        abort(400)
    cr.status = 'approved' if decision=='approve' else 'denied'
    db.session.commit()

    # Now update the parent recording’s overall status:
    rec = cr.recording
    all_reqs = rec.consent_requests
    if any(r.status=='denied' for r in all_reqs):
        rec.consent_status = 'denied'
        rec.is_shared     = False
    elif all(r.status=='approved' for r in all_reqs):
        rec.consent_status = 'approved'
        rec.is_shared     = True
    # else still pending
    db.session.commit()

    flash("Your response has been recorded.")
    return redirect(url_for('consent_requests'))


@app.route('/feed')
@login_required
def feed():
    # 1) Public recordings from public users
    public_recs = (
        Recording.query
        .join(User, Recording.user_id == User.id)
        .filter(Recording.is_shared == True, User.is_public_account == True)
        .order_by(Recording.timestamp.desc())
        .all()
    )

    # 2) Private recordings from your friends
    friend_ids = [u.id for u in current_user.friends]
    private_recs = (
        Recording.query
        .join(User, Recording.user_id == User.id)
        .filter(
            Recording.is_shared == True,
            Recording.user_id.in_(friend_ids),
            User.is_public_account == False
        )
        .order_by(Recording.timestamp.desc())
        .all()
    )

    # Debug prints
    print("🔍 Public in feed:", [r.id for r in public_recs])
    print("🔍 Private in feed:", [r.id for r in private_recs])

    return render_template(
        'feed.html',
        public_recordings=public_recs,
        private_recordings=private_recs
    )







@app.get("/health")
def health():
    """Liveness check: confirms the Flask process is responding."""
    return {"status": "ok"}, 200


@app.get("/health/ready")
def health_ready():
    """Readiness check: verifies that the configured database can answer a query."""
    from sqlalchemy import text
    try:
        db.session.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}, 200
    except Exception:
        db.session.rollback()
        app.logger.exception("Database readiness check failed.")
        return {"status": "error", "database": "unavailable"}, 503


if __name__ == '__main__':
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        debug=app.config.get("ENVIRONMENT") == "development",
    )

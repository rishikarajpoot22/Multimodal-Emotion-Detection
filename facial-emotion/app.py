import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    RTCConfiguration,
    VideoProcessorBase,
)
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
from pathlib import Path
import threading
from collections import deque

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Facial Emotion Detection",
    page_icon="😊",
    layout="wide",
)

st.title("😊 Facial Emotion Detection")
st.write(
    "Detect facial expressions from an uploaded image "
    "or continuously using your webcam."
)

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# This is an initial heuristic threshold, not a calibrated probability cutoff.
UNCERTAINTY_THRESHOLD = 40.0
SMOOTHING_FRAMES = 10

# --------------------------------------------------
# MODEL ARCHITECTURE — SAME AS TRAINING
# --------------------------------------------------
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# --------------------------------------------------
# LOAD TRAINED MODEL AND FACE DETECTOR
# --------------------------------------------------
@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "models" / "emotion_cnn_improved.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = EmotionCNN(num_classes=7)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@st.cache_resource
def load_face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("Could not load the face detector.")
    return detector


TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


def predict_face(face_rgb, model):
    """Return the top facial-expression category, confidence, and class scores."""
    face_image = Image.fromarray(face_rgb).convert("RGB")
    input_tensor = TRANSFORM(face_image).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
    index = int(torch.argmax(probabilities))
    return EMOTIONS[index], float(probabilities[index]) * 100, probabilities.tolist()


def detect_largest_face(rgb_image, detector):
    """Return the largest face box and cropped face."""
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )
    if len(faces) == 0:
        return None, None

    x, y, width, height = max(faces, key=lambda item: item[2] * item[3])
    margin_x = int(width * 0.10)
    margin_y = int(height * 0.10)
    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(rgb_image.shape[1], x + width + margin_x)
    bottom = min(rgb_image.shape[0], y + height + margin_y)
    crop = rgb_image[top:bottom, left:right]
    return (x, y, width, height), crop

# --------------------------------------------------
# REAL-TIME VIDEO PROCESSOR
# --------------------------------------------------
class EmotionVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.model = load_model()
        self.detector = load_face_detector()
        self.lock = threading.Lock()
        # Average the probability scores from the latest frames to reduce flicker.
        self.probability_history = deque(maxlen=SMOOTHING_FRAMES)

    def recv(self, frame):
        rgb = frame.to_ndarray(format="rgb24")
        with self.lock:
            box, crop = detect_largest_face(rgb, self.detector)

            if box is not None and crop is not None and crop.size > 0:
                try:
                    _, _, probabilities = predict_face(crop, self.model)
                    self.probability_history.append(probabilities)
                    averaged_probabilities = np.mean(self.probability_history, axis=0)
                    best_index = int(np.argmax(averaged_probabilities))
                    smoothed_confidence = float(averaged_probabilities[best_index]) * 100

                    if smoothed_confidence < UNCERTAINTY_THRESHOLD:
                        label = f"Uncertain prediction ({smoothed_confidence:.1f}%)"
                    else:
                        label = f"{EMOTIONS[best_index].title()} ({smoothed_confidence:.1f}%)"

                    x, y, width, height = box
                    cv2.rectangle(rgb, (x, y), (x + width, y + height), (0, 255, 0), 2)
                    cv2.putText(
                        rgb,
                        label,
                        (x, max(25, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                except Exception as error:
                    print(f"Prediction error: {error}")
                    cv2.putText(
                        rgb,
                        "Prediction unavailable",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 0, 0),
                        2,
                    )
            else:
                # Do not let an old face's scores affect a newly detected face.
                self.probability_history.clear()
                cv2.putText(
                    rgb,
                    "No face detected",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2,
                )

        return frame.from_ndarray(rgb, format="rgb24")

# --------------------------------------------------
# TABS
# --------------------------------------------------
upload_tab, webcam_tab, snapshot_tab, analysis_tab = st.tabs([
    "🖼️ Image Upload",
    "🎥 Live Webcam",
    "📸 Capture Webcam Photo",
    "📊 Prediction Analysis",
])

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------
with upload_tab:
    st.header("Emotion detection from an image")
    st.write("Upload a photo to detect and crop the largest visible face.")

    uploaded_file = st.file_uploader(
        "Choose a JPG or PNG image",
        type=["jpg", "jpeg", "png"],
        key="image_upload",
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded image", width=350)

            if st.button("Detect Face and Expression", type="primary"):
                with st.spinner("Detecting face and predicting expression..."):
                    model = load_model()
                    detector = load_face_detector()
                    rgb = np.array(image)
                    box, crop = detect_largest_face(rgb, detector)

                    if crop is None:
                        st.session_state.pop("latest_image_analysis", None)
                        st.warning(
                            "No face detected. Try a clear, front-facing photo with good lighting."
                        )
                    else:
                        emotion, confidence, probabilities = predict_face(crop, model)
                        x, y, width, height = box
                        boxed = rgb.copy()
                        cv2.rectangle(
                            boxed,
                            (x, y),
                            (x + width, y + height),
                            (0, 255, 0),
                            3,
                        )

                        st.session_state["latest_image_analysis"] = {
                            "original": rgb,
                            "boxed": boxed,
                            "crop": crop.copy(),
                            "emotion": emotion,
                            "confidence": confidence,
                            "probabilities": probabilities,
                        }

            analysis = st.session_state.get("latest_image_analysis")
            if analysis is not None:
                col1, col2 = st.columns(2)
                with col1:
                    st.image(
                        analysis["boxed"],
                        caption="Detected face",
                        width=350,
                    )
                with col2:
                    st.image(
                        analysis["crop"],
                        caption="Cropped face sent to CNN",
                        width=250,
                    )

                st.success(
                    f"Predicted facial-expression category: "
                    f"{analysis['emotion'].title()}"
                )
                st.info(
                    "For the full confidence score and class-by-class breakdown, "
                    "open the Prediction Analysis tab."
                )

        except Exception as error:
            st.error(f"Image processing failed: {error}")

# --------------------------------------------------
# WEBCAM PHOTO CAPTURE
# --------------------------------------------------
with snapshot_tab:
    st.header("Take a webcam photo and analyze it")
    st.write(
        "Use your camera preview, click **Take photo**, and then analyze that "
        "single captured image. This is separate from continuous live detection."
    )

    captured_photo = st.camera_input(
        "Take a photo",
        key="single_webcam_photo",
    )

    if captured_photo is not None:
        try:
            captured_image = Image.open(captured_photo).convert("RGB")
            st.image(captured_image, caption="Captured webcam photo", width=400)

            if st.button("Analyze Captured Photo", type="primary"):
                with st.spinner("Detecting face and predicting expression..."):
                    model = load_model()
                    detector = load_face_detector()
                    captured_rgb = np.array(captured_image)
                    box, crop = detect_largest_face(captured_rgb, detector)

                    if crop is None:
                        st.session_state.pop("latest_snapshot_analysis", None)
                        st.warning(
                            "No face detected in the captured photo. Try facing the camera "
                            "directly with good lighting, then take another photo."
                        )
                    else:
                        emotion, confidence, probabilities = predict_face(crop, model)
                        x, y, width, height = box
                        boxed = captured_rgb.copy()
                        cv2.rectangle(
                            boxed,
                            (x, y),
                            (x + width, y + height),
                            (0, 255, 0),
                            3,
                        )

                        st.session_state["latest_snapshot_analysis"] = {
                            "original": captured_rgb,
                            "boxed": boxed,
                            "crop": crop.copy(),
                            "emotion": emotion,
                            "confidence": confidence,
                            "probabilities": probabilities,
                        }

            snapshot = st.session_state.get("latest_snapshot_analysis")
            if snapshot is not None:
                col1, col2 = st.columns(2)
                with col1:
                    st.image(
                        snapshot["boxed"],
                        caption="Captured photo with detected face",
                        width=400,
                    )
                with col2:
                    st.image(
                        snapshot["crop"],
                        caption="Face crop analyzed by the CNN",
                        width=250,
                    )

                st.success(
                    f"Predicted facial-expression category: {snapshot['emotion'].title()}"
                )
                st.metric("Model confidence", f"{snapshot['confidence']:.2f}%")
                st.caption(
                    "The score represents the model's confidence among its trained categories, "
                    "not a measurement of the person's actual feelings."
                )
        except Exception as error:
            st.error(f"Captured-photo analysis failed: {error}")


# --------------------------------------------------
# PREDICTION ANALYSIS
# --------------------------------------------------
with analysis_tab:
    st.header("Prediction confidence and class analysis")
    st.write(
        "Review the model's score distribution for the most recently analyzed image."
    )

    analysis = st.session_state.get("latest_image_analysis")

    if analysis is None:
        st.info(
            "No image has been analyzed yet. Go to the Image Upload tab, "
            "upload a photo, and select 'Detect Face and Expression'."
        )
    else:
        st.metric(
            "Predicted category",
            analysis["emotion"].title(),
        )
        st.metric(
            "Model confidence",
            f"{analysis['confidence']:.2f}%",
        )

        ranked_scores = sorted(
            zip(EMOTIONS, analysis["probabilities"]),
            key=lambda item: item[1],
            reverse=True,
        )
        st.subheader("All seven category scores")
        chart_data = {
            "Facial-expression category": [label.title() for label, _ in ranked_scores],
            "Model score (%)": [round(score * 100, 2) for _, score in ranked_scores],
        }
        st.bar_chart(
            {
                "Model score (%)": [
                    round(dict(zip(EMOTIONS, analysis["probabilities"])).get(label, 0) * 100, 2)
                    for label in EMOTIONS
                ]
            }
        )

        st.subheader("Ranked scores")
        for label, score in ranked_scores:
            st.write(f"**{label.title()}** — {score * 100:.2f}%")
            st.progress(float(score))

        st.caption(
            "These scores describe how the model distributes its predictions among "
            "the seven trained categories. They are not calibrated probabilities of "
            "a person's actual feelings. Facial expressions alone cannot reliably "
            "establish someone's internal emotional state."
        )

# --------------------------------------------------
# CONTINUOUS WEBCAM
# --------------------------------------------------
with webcam_tab:
    st.header("Continuous real-time facial expression detection")
    st.info(
        "Click START once to begin the live feed. The camera will continue "
        "processing frames until you stop it."
    )

    rtc_configuration = RTCConfiguration({
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    })

    context = webrtc_streamer(
        key="emotion-live-camera",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=rtc_configuration,
        video_processor_factory=EmotionVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if context.state.playing:
        st.success("Live camera is running. The green box and label update as the model processes your face.")
        st.caption(
            "The displayed percentage is the model's smoothed confidence across recent frames, "
            "not a measurement of someone's actual feelings. Facial expressions alone cannot "
            "reliably establish a person's internal emotional state."
        )
    else:
        st.write("Camera is stopped. Press START in the video panel to begin.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()
st.caption("Multimodal Emotion Detection Project | Facial CNN Module")

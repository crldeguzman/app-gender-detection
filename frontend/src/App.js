import React, { useState, useRef, useCallback } from "react";
import Webcam from "react-webcam";
import axios from "axios";
import "./App.css";

// --- Backend API URL ---
const API_URL = "http://127.0.0.1:5000/predict";

function App() {
  // Controls the main page view
  const [view, setView] = useState("idle"); // 'idle', 'loading', 'result'

  // Controls the "Take Picture" modal
  const [isModalOpen, setIsModalOpen] = useState(false);

  // Holds the captured image inside the modal for verification
  const [snapshot, setSnapshot] = useState(null);

  // Tracks if the static <img> tag has finished loading
  const [isImageLoaded, setIsImageLoaded] = useState(false);

  const [imageSrc, setImageSrc] = useState(null);
  const [predictions, setPredictions] = useState([]);
  const [frameSize, setFrameSize] = useState([0, 0]);
  const [error, setError] = useState("");

  const webcamRef = useRef(null);
  const imageRef = useRef(null);
  const fileInputRef = useRef(null);
  const liveIntervalRef = useRef(null);

  const isLive = liveIntervalRef.current != null;

  const stopLiveDetection = () => {
    if (liveIntervalRef.current) {
      clearInterval(liveIntervalRef.current);
      liveIntervalRef.current = null;
    }
  };

  // --- UPDATED clearState ---
  const clearState = () => {
    setView("idle"); // Back to welcome screen
    setImageSrc(null);
    setPredictions([]);
    setError("");
    stopLiveDetection();
    setIsImageLoaded(false); // Reset image load state
  };

  const base64ToFile = async (base64, filename) => {
    const res = await fetch(base64);
    const blob = await res.blob();
    return new File([blob], filename, { type: "image/jpeg" });
  };

  // --- UPDATED getPredictions ---
  const getPredictions = async (imageFile) => {
    stopLiveDetection();

    // Clear any old results and show loading spinner
    setView("loading");
    setImageSrc(null); // Clear old image
    setPredictions([]);
    setError("");
    setIsImageLoaded(false); // Reset load state

    const formData = new FormData();
    formData.append("file", imageFile);

    try {
      const response = await axios.post(API_URL, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      const { predictions, frame_size } = response.data;
      setPredictions(predictions);
      setFrameSize(frame_size);
      // Set the image source and switch view to 'result'
      setImageSrc(URL.createObjectURL(imageFile));
      setView("result");
      // NOTE: isImageLoaded will be set to true by the <img>'s onLoad
    } catch (err) {
      console.error(err);
      setError(
        "Prediction failed. Is the backend server running? (See console for details)"
      );
      setView("idle");
    }
  };

  // "Predict from File" button handler
  const handleFileUpload = (event) => {
    const file = event.target.files[0];
    if (file) {
      getPredictions(file);
    }
  };

  // "Take Picture" button handler
  const handleOpenSnapshotModal = () => {
    clearState();
    setSnapshot(null);
    setIsModalOpen(true);
  };

  // "Start Live" button handler
  const toggleLiveDetection = () => {
    if (liveIntervalRef.current) {
      // Stop live detection
      stopLiveDetection();
      clearState(); // Reset to idle
    } else {
      // Start live detection
      clearState(); // Clear any previous state
      setView("result"); // Use result view to show feed
      liveIntervalRef.current = setInterval(predictLiveFrame, 1000);
    }
  };

  // == Modal-specific Functions ==
  const captureSnapshot = useCallback(() => {
    if (webcamRef.current) {
      const base64 = webcamRef.current.getScreenshot();
      setSnapshot(base64); // Show verification screen
    }
  }, [webcamRef]);

  const retakeSnapshot = () => {
    setSnapshot(null); // Go back to webcam view
  };

  const handleUsePicture = useCallback(async () => {
    if (snapshot) {
      const imageFile = await base64ToFile(snapshot, "snapshot.jpg");
      setIsModalOpen(false); // Close modal
      setSnapshot(null); // Clear modal snapshot
      getPredictions(imageFile); // Send for prediction
    }
  }, [snapshot]);

  const handleCloseModal = () => {
    setIsModalOpen(false);
    setSnapshot(null);
  };

  // --- Live Detection Frame Handler ---
  const predictLiveFrame = useCallback(async () => {
    if (webcamRef.current) {
      const base64 = webcamRef.current.getScreenshot({
        width: 640,
        height: 480,
      });
      if (base64) {
        const imageFile = await base64ToFile(base64, "webcam_frame.jpg");
        const formData = new FormData();
        formData.append("file", imageFile);
        try {
          const response = await axios.post(API_URL, formData);
          const { predictions, frame_size } = response.data;
          setPredictions(predictions);
          setFrameSize(frame_size);
          setImageSrc(base64);
        } catch (err) {
          console.error(err);
          setError("Live feed failed.");
          stopLiveDetection();
          setView("idle");
        }
      }
    }
  }, [webcamRef, isLive]);

  // --- UPDATED renderPredictionBoxes ---
  const renderPredictionBoxes = () => {
    let scaleX, scaleY;

    // Check if in live mode
    const amLive = liveIntervalRef.current != null;

    // --- NEW GUARD CLAUSE ---
    // For static images, wait until the image has loaded AND its ref is available
    if (!amLive && (!isImageLoaded || !imageRef.current)) {
      return null;
    }
    // --- END NEW GUARD ---

    if (amLive && webcamRef.current?.video) {
      const video = webcamRef.current.video;
      scaleX = video.clientWidth / frameSize[0];
      scaleY = video.clientHeight / frameSize[1];
    } else if (imageRef.current) {
      // This block will now run correctly *after* the image has loaded
      scaleX = imageRef.current.clientWidth / frameSize[0];
      scaleY = imageRef.current.clientHeight / frameSize[1];
    } else {
      // This will now only catch the live-mode-starting case
      return null;
    }

    if (predictions.length === 0) return null;

    return predictions.map((pred, index) => {
      const { box, gender, age, confidence } = pred;
      const [x, y, w, h] = box;
      const style = {
        left: `${x * scaleX}px`,
        top: `${y * scaleY}px`,
        width: `${w * scaleX}px`,
        height: `${h * scaleY}px`,
      };
      const label = `${gender} (${(confidence * 100).toFixed(0)}%), ${age} yrs`;
      return (
        <div key={index} className="prediction-box" style={style}>
          <div className="prediction-label">{label}</div>
        </div>
      );
    });
  };

  // --- RENDER LOGIC ---

  // This value MUST be calculated fresh on every render
  const amLive = liveIntervalRef.current != null;

  // --- UPDATED renderMainContent ---
  const renderMainContent = () => {
    switch (view) {
      case "idle":
        return (
          <div className="welcome-container">
            <h2>Welcome to the Age & Gender Predictor</h2>
            <p>
              Use the buttons above to start a prediction from a file, your
              webcam, or a live video feed.
            </p>
          </div>
        );
      case "loading":
        return <div className="loading-spinner">Predicting...</div>;
      case "result":
        return (
          <div className="image-container">
            {renderPredictionBoxes()}
            {amLive ? (
              <Webcam
                ref={webcamRef}
                audio={false}
                screenshotFormat="image/jpeg"
                videoConstraints={{ width: 640, height: 480 }}
              />
            ) : (
              // --- UPDATED <img> TAG ---
              imageSrc && (
                <img
                  ref={imageRef}
                  src={imageSrc}
                  alt="Prediction"
                  onLoad={() => setIsImageLoaded(true)} // Set load state to true
                />
              )
            )}
          </div>
        );
      default:
        return null;
    }
  };

  return (
    <div className="App">
      <header>
        <h1>Age & Gender Prediction</h1>
      </header>

      <div className="controls">
        <label htmlFor="file-upload" className="custom-file-upload">
          Predict from File
        </label>
        <input
          id="file-upload"
          type="file"
          accept="image/*"
          ref={fileInputRef}
          onChange={handleFileUpload}
          disabled={amLive}
        />
        <button onClick={handleOpenSnapshotModal} disabled={amLive}>
          Take Picture
        </button>
        <button onClick={toggleLiveDetection}>
          {amLive ? "Stop Live Detection" : "Start Live Detection"}
        </button>
      </div>

      {error && <p style={{ color: "red", textAlign: "center" }}>{error}</p>}
      <div className="predictor-container">{renderMainContent()}</div>

      {/* --- 
        SNAPSHOT MODAL 
      --- */}
      {isModalOpen && (
        <div className="modal-overlay">
          <div className="modal-content">
            <h3>Take Picture</h3>

            {!snapshot ? (
              <>
                <Webcam
                  ref={webcamRef}
                  audio={false}
                  screenshotFormat="image/jpeg"
                  videoConstraints={{ width: 640, height: 480 }}
                />
                <div className="modal-controls">
                  <button onClick={captureSnapshot}>Capture</button>
                  <button
                    onClick={handleCloseModal}
                    className="button-secondary"
                  >
                    Cancel
                  </button>
                </div>
              </>
            ) : (
              <>
                <img src={snapshot} alt="Snapshot preview" />
                <div className="modal-controls">
                  <button onClick={handleUsePicture}>Use Picture</button>
                  <button onClick={retakeSnapshot} className="button-secondary">
                    Retake
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default App;

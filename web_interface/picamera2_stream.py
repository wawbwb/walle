"""
Enhanced Pi Camera 2 stream with YOLO object detection and tracking

Note: only cameras connected to the Raspberry Pi via the 
CSI ribbon cable work; USB webcameras are unfortunately
not supported by this code.
"""

import io
import logging
import socketserver
import cv2
import numpy as np
import torch
import random
import time
import os
from http import server
from threading import Thread, Condition, Event, Lock
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput
from torchvision import transforms
import torchvision

# Try to import MNN, fallback gracefully if not available
try:
    import MNN
    MNN_AVAILABLE = True
except ImportError:
    MNN_AVAILABLE = False
    print("Warning: MNN not available, detection features will be disabled")


PAGE = """\
<html>
<head>
<title>picamera2 MJPEG stream with Object Detection</title>
</head>
<body>
<h1>Picamera2 MJPEG Streaming with YOLO Detection</h1>
<img src="stream.mjpg" width="640" height="480" />
<p>Detection: <span id="status">Ready</span></p>
</body>
</html>
"""

# YOLO detection classes and functions (from trace.py)
CLASS_NAMES = ['cat', 'dog']

def xywh2xyxy(x):
    """Convert boxes from xywh format to xyxy format"""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
    return y

def letterbox(img, new_shape=(320, 320), color=(114, 114, 114), stride=32):
    """Letterbox image for YOLO input"""
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):  
        new_shape = (new_shape, new_shape)
    
    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    
    dw /= 2  # divide padding into 2 sides
    dh /= 2
    
    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, ratio, (dw, dh)

def non_max_suppression_mnnd(prediction, conf_thres=0.25, iou_thres=0.45, nc=None):
    """Non-maximum suppression for MNN detection results"""
    output = [torch.zeros((0, 6), device=prediction.device)] * prediction.shape[0]
    max_wh = 4096  # maximum box width and height
    
    # Candidates
    xc = prediction[..., 4] > conf_thres  # candidates
    
    for xi, x in enumerate(prediction):  # image index, image inference
        x = x[xc[xi]]  # confidence
        
        if not x.shape[0]:
            continue
            
        # Compute conf
        obj_conf = x[:, 4:5]
        cls_conf = obj_conf * x[:, 5:]
        
        # Box (center x, center y, width, height) to (x1, y1, x2, y2)
        box = xywh2xyxy(x[:, :4])
        
        # Detections matrix nx6 (xyxy, conf, cls)
        conf, j = cls_conf.max(1, keepdim=True)
        x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]
        
        # Check shape
        if x.shape[0] == 0:
            continue
            
        # Batched NMS
        c = x[:, 5:6] * max_wh  # classes
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores
        i = torchvision.ops.nms(boxes, scores, iou_thres)  # NMS
        output[xi] = x[i].view(-1, 6)
        
    return output

def plot_one_box(x, im, color=None, line_thickness=3):
    """Plot one bounding box on image"""
    tl = line_thickness or round(0.002 * (im.shape[0] + im.shape[1]) / 2) + 1  # line/font thickness
    color = color or [random.randint(0, 255) for _ in range(3)]
    c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
    cv2.rectangle(im, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
    
    # Add label
    cls_id = int(x[5])
    cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
    label = f'{cls_name} {x[4]:.2f}'
    t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tl - 1)[0]
    c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3
    cv2.rectangle(im, c1, c2, color, -1, cv2.LINE_AA)  # filled
    cv2.putText(im, label, (c1[0], c1[1] - 2), 0, tl / 3, [255, 255, 255], thickness=tl - 1, lineType=cv2.LINE_AA)

def compute_motion(prev, curr, prev_area, curr_area, xy_thresh=15, area_thresh=0.15):
    """Compute motion direction based on position and area changes"""
    if curr is None:
        return 'disappeared'
    if prev is None:
        return 'appeared'
    
    dx, dy = curr[0] - prev[0], curr[1] - prev[1]
    delta_area = (curr_area - prev_area) / (prev_area + 1e-5)
    
    direction = 'stay'
    
    # Check for lateral movement
    if abs(dx) > xy_thresh and abs(dx) > abs(dy):
        direction = 'right' if dx > 0 else 'left'
    elif abs(dy) > xy_thresh:
        direction = 'down' if dy > 0 else 'up'
    
    # Check for depth movement based on area change
    if delta_area > area_thresh:
        return 'backward'  # Getting closer (area increased)
    elif delta_area < -area_thresh:
        return 'forward'   # Moving away (area decreased)
        
    return direction


# ================================================================
class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = Condition()
        self.detection_enabled = False
        self.detection_lock = Lock()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()

    def enable_detection(self, enabled=True):
        """Enable/disable detection processing"""
        with self.detection_lock:
            self.detection_enabled = enabled

    def is_detection_enabled(self):
        """Check if detection is enabled"""
        with self.detection_lock:
            return self.detection_enabled


output: StreamingOutput = StreamingOutput()


# ================================================================
class YOLOTracker:
    """YOLO object tracker using MNN inference"""
    
    def __init__(self, model_path="best_sim.mnn", conf_thresh=0.3, iou_thresh=0.45):
        self.model_path = model_path
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.interpreter = None
        self.session = None
        self.input_tensor = None
        self.output_tensor = None
        
        # Tracking state
        self.last_positions = {}
        self.last_areas = {}
        self.last_cmd_time = time.time()
        self.motion_callback = None
        
        # Try to load the MNN model
        if MNN_AVAILABLE:
            self.load_model()
    
    def load_model(self):
        """Load MNN model"""
        try:
            # Get the full path to the model file
            yolo_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'YOLOv5-Lite')
            full_model_path = os.path.join(yolo_dir, self.model_path)
            
            if not os.path.exists(full_model_path):
                logging.error(f"Model file not found: {full_model_path}")
                return False
            
            self.interpreter = MNN.Interpreter(full_model_path)
            self.session = self.interpreter.createSession()
            self.input_tensor = self.interpreter.getSessionInput(self.session)
            self.output_tensor = self.interpreter.getSessionOutput(self.session)
            
            logging.info(f"MNN model loaded successfully: {self.model_path}")
            return True
            
        except Exception as e:
            logging.error(f"Failed to load MNN model: {e}")
            return False
    
    def detect_and_track(self, frame):
        """Perform detection and tracking on a frame"""
        if not MNN_AVAILABLE or self.interpreter is None:
            return frame, {}
        
        try:
            # Preprocess frame
            img, ratio, dwdh = letterbox(frame, 320)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = transforms.ToTensor()(img).unsqueeze(0).numpy().astype(np.float32)
            
            # Run inference
            self.input_tensor.copyFrom(MNN.Tensor((1, 3, 320, 320), MNN.Halide_Type_Float, img, MNN.Tensor_DimensionType_Caffe))
            self.interpreter.runSession(self.session)
            
            # Get output
            output = np.array(self.output_tensor.getData()).reshape(self.output_tensor.getShape())
            output = torch.from_numpy(output)
            detections = non_max_suppression_mnnd(output, self.conf_thresh, self.iou_thresh, nc=80)[0]
            
            # Process detections
            im = frame.copy()
            h, w = frame.shape[:2]
            curr_time = time.time()
            tracked = {}
            
            if detections.shape[0] > 0:
                # Scale coordinates back to original image
                detections[:, [0, 2]] -= dwdh[0]  # x padding
                detections[:, [1, 3]] -= dwdh[1]  # y padding
                detections[:, :4] /= ratio[0]
                detections[:, 0::2].clamp_(0, w)  # x
                detections[:, 1::2].clamp_(0, h)  # y
                
                # Draw detections and track objects
                for det in detections:
                    cls_id = int(det[5])
                    if cls_id >= len(CLASS_NAMES):
                        continue
                    
                    # Calculate center and area
                    cx = float((det[0] + det[2]) / 2)
                    cy = float((det[1] + det[3]) / 2)
                    area = float((det[2] - det[0]) * (det[3] - det[1]))
                    
                    tracked[cls_id] = ((cx, cy), area)
                    plot_one_box(det, im)
            
            # Generate motion commands every second
            if curr_time - self.last_cmd_time >= 1.0:
                motion_data = {}
                for cls_id in range(len(CLASS_NAMES)):
                    prev_pos = self.last_positions.get(cls_id)
                    prev_area = self.last_areas.get(cls_id, 0)
                    curr_info = tracked.get(cls_id, (None, None))
                    
                    direction = compute_motion(prev_pos, curr_info[0], prev_area, curr_info[1])
                    motion_data[CLASS_NAMES[cls_id]] = direction
                    
                    # Update tracking state
                    if curr_info[0] is not None:
                        self.last_positions[cls_id] = curr_info[0]
                        self.last_areas[cls_id] = curr_info[1]
                    elif cls_id in self.last_positions:
                        # Object disappeared, remove from tracking
                        del self.last_positions[cls_id]
                        del self.last_areas[cls_id]
                
                # Trigger motion callback if set
                if self.motion_callback and motion_data:
                    self.motion_callback(motion_data)
                
                self.last_cmd_time = curr_time
            
            return im, tracked
            
        except Exception as e:
            logging.error(f"Detection error: {e}")
            return frame, {}
    
    def set_motion_callback(self, callback):
        """Set callback function for motion events"""
        self.motion_callback = callback


# ================================================================
class StreamingHandler(server.BaseHTTPRequestHandler):
    """Handle the web server requests with enhanced detection capabilities"""
    
    def do_GET(self):
        if self.path == '/':
            self.send_response(301)
            self.send_header('Location', '/index.html')
            self.end_headers()
        elif self.path == '/index.html':
            content = PAGE.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Content-Length', len(content))
            self.end_headers()
            self.wfile.write(content)
        elif self.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Age', 0)
            self.send_header('Cache-Control', 'no-cache, private')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
            self.end_headers()
            try:
                while True:
                    with output.condition:
                        output.condition.wait()
                        frame = output.frame
                    
                    # Process frame with detection if enabled
                    if output.is_detection_enabled() and hasattr(self.server, 'tracker'):
                        try:
                            # Convert JPEG to OpenCV format
                            nparr = np.frombuffer(frame, np.uint8)
                            cv_frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                            
                            if cv_frame is not None:
                                # Perform detection and tracking
                                processed_frame, detections = self.server.tracker.detect_and_track(cv_frame)
                                
                                # Convert back to JPEG
                                _, buffer = cv2.imencode('.jpg', processed_frame)
                                frame = buffer.tobytes()
                        
                        except Exception as e:
                            logging.error(f"Detection processing error: {e}")
                    
                    self.wfile.write(b'--FRAME\r\n')
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', len(frame))
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b'\r\n')
                    
            except Exception as e:
                logging.warning(
                    'Removed streaming client %s: %s',
                    self.client_address, str(e))
        else:
            self.send_error(404)
            self.end_headers()


# ================================================================
class StreamingServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    
    def __init__(self, server_address, RequestHandlerClass):
        super().__init__(server_address, RequestHandlerClass)
        self.tracker = None


# ================================================================
class PiCameraStreamer:
    """Enhanced class to manage starting and stopping the Pi Camera stream with YOLO detection"""

    stream_active: bool = False
    detection_active: bool = False
    stream_thread: Thread | None = None
    picam2: Picamera2 | None = None
    streaming_server: StreamingServer | None = None
    tracker: YOLOTracker | None = None

    def __init__(self, model_path="best_sim.mnn", conf_thresh=0.3, iou_thresh=0.45):
        """
        Constructor
        :param model_path: Path to MNN model file
        :param conf_thresh: Confidence threshold for detections
        :param iou_thresh: IoU threshold for NMS
        """
        # Initialize YOLO tracker
        if MNN_AVAILABLE:
            self.tracker = YOLOTracker(model_path, conf_thresh, iou_thresh)
            logging.info("YOLO tracker initialized")
        else:
            logging.warning("MNN not available, detection features disabled")

    # ------------------------------------------------------------
    def is_stream_active(self) -> bool:
        """
        Check if the stream is active
        :return: True if camera stream is active, False otherwise
        """
        global output
        return (self.stream_active and self.picam2 is not None and output is not None 
            and self.streaming_server is not None and self.stream_thread is not None)

    # ------------------------------------------------------------
    def is_detection_active(self) -> bool:
        """
        Check if object detection is active
        :return: True if detection is active, False otherwise
        """
        return self.detection_active and MNN_AVAILABLE and self.tracker is not None

    # ------------------------------------------------------------
    def start_stream(self, enable_detection=False) -> (bool, str):
        """
        Start the camera stream
        :param enable_detection: Enable object detection and tracking
        :return: Tuple of (success, error_message)
        """
        error = ""
        global output

        try:
            if self.stop_stream():
                self.picam2 = Picamera2()
                output = StreamingOutput()

                self.picam2.configure(self.picam2.create_video_configuration(main={"size": (640, 480)}))
                self.picam2.set_controls({"FrameDurationLimits":(33333,100000),"ExposureValue":6.0, "Brightness":0.1})
                self.picam2.start_recording(MJPEGEncoder(), FileOutput(output))

                # Enable detection if requested and available
                if enable_detection and MNN_AVAILABLE and self.tracker is not None:
                    output.enable_detection(True)
                    self.detection_active = True
                    logging.info("Object detection enabled")
                else:
                    output.enable_detection(False)
                    self.detection_active = False

                address = ('', 8080)
                self.streaming_server = StreamingServer(address, StreamingHandler)
                
                # Pass tracker to server if available
                if self.tracker is not None:
                    self.streaming_server.tracker = self.tracker
                
                self.stream_thread = Thread(target = self.__stream_thread)
                self.stream_thread.start()
                self.stream_active = True

        except Exception as ex:
            error = repr(ex)
            logging.error(f'Failed to start PiCamera2 stream: {repr(ex)}')
            self.stop_stream()

        return (self.is_stream_active(), error)

    # ------------------------------------------------------------
    def stop_stream(self) -> bool:
        """
        Stop the camera stream
        :return: True if camera stream has stopped, False otherwise
        """
        try:
            global output
            
            # Stop detection
            self.detection_active = False
            if output is not None:
                output.enable_detection(False)
            
            if self.picam2 is not None:
                self.picam2.stop_recording()
                self.picam2.close()
                self.picam2 = None
                
            if self.streaming_server is not None:
                self.streaming_server.shutdown()
                self.streaming_server.server_close()
                self.streaming_server = None

            if self.stream_thread is not None:
                self.stream_thread.join(1)
                self.stream_thread = None
                self.stream_active = False

            output = None
            
        except Exception as ex:
            print(repr(ex))
            logging.error(f'Failed to stop PiCamera2 stream: {repr(ex)}')

        return not self.is_stream_active()

    # ------------------------------------------------------------
    def toggle_detection(self, enable=None) -> bool:
        """
        Toggle object detection on/off
        :param enable: True to enable, False to disable, None to toggle current state
        :return: Current detection state
        """
        global output
        
        if not MNN_AVAILABLE or self.tracker is None:
            logging.warning("MNN not available, cannot enable detection")
            return False
        
        if output is None:
            logging.warning("Stream not active, cannot toggle detection")
            return False
        
        if enable is None:
            enable = not self.detection_active
        
        self.detection_active = enable
        output.enable_detection(enable)
        
        status = "enabled" if enable else "disabled"
        logging.info(f"Object detection {status}")
        
        return self.detection_active

    # ------------------------------------------------------------
    def set_motion_callback(self, callback):
        """
        Set callback function for motion detection events
        :param callback: Function to call with motion data
        """
        if self.tracker is not None:
            self.tracker.set_motion_callback(callback)

    # ------------------------------------------------------------
    def get_detection_status(self) -> dict:
        """
        Get current detection status and capabilities
        :return: Dictionary with status information
        """
        return {
            'mnn_available': MNN_AVAILABLE,
            'tracker_loaded': self.tracker is not None and MNN_AVAILABLE,
            'stream_active': self.is_stream_active(),
            'detection_active': self.is_detection_active(),
            'class_names': CLASS_NAMES
        }

    # ------------------------------------------------------------
    def __stream_thread(self):
        """Run the streaming server in a thread"""
        try:
            self.streaming_server.serve_forever()
        except KeyboardInterrupt:
            pass


"""
if not streaming and :

        thread = Thread(target = streamer_thread)
        thread.start()
        streaming = 1
        return 0
        # Check, if service is already running
        #result = subprocess.run(['systemctl', 'is-active', "--quiet", "camera-streamer"])
        #if (result.returncode == 0):
        #    streaming = 1
        #    return 0

        # Turn on stream
        #subprocess.run(['sudo', 'systemctl', 'start', "--quiet", "camera-streamer"])
        # ... and check again
        #result = subprocess.run(['systemctl', 'is-active', "--quiet", "camera-streamer"])

        #if (result.returncode == 0):
        #    streaming = 1
        #    return 0
        #else:
        #    return 1

    else:
        return 0
        # Turn off stream
        #result = subprocess.run(['sudo', 'systemctl', 'stop', "--quiet", "camera-streamer"])
        #if (result.returncode == 0):
        #    streaming = 0
        #    return 0
        #else:
        #    return 1
        """

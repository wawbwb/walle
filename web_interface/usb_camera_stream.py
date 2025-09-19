"""
USB Camera stream with YOLO object detection and tracking

This module provides support for USB webcameras, complementing the existing
PiCamera2 implementation for CSI cameras.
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
<title>USB Camera MJPEG stream with Object Detection</title>
</head>
<body>
<h1>USB Camera MJPEG Streaming with YOLO Detection</h1>
<img src="stream.mjpg" width="640" height="480" />
<p>Detection: <span id="status">Ready</span></p>
</body>
</html>
"""

class StreamingOutput:
    """Class to handle streaming output for MJPEG"""
    
    def __init__(self):
        self.buffer = io.BytesIO()
        self.condition = Condition()
    
    def write(self, buf):
        """Write frame data to buffer"""
        if buf.startswith(b'\xff\xd8'):
            # New frame, notify all waiting threads
            with self.condition:
                self.buffer.seek(0)
                self.buffer.write(buf)
                self.buffer.truncate()
                self.condition.notify_all()

# YOLO detection classes and functions (copied from picamera2_stream.py)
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
        direction = 'up' if dy < 0 else 'down'
    
    # Check for depth movement
    if abs(delta_area) > area_thresh:
        if direction == 'stay':
            direction = 'closer' if delta_area > 0 else 'away'
        else:
            direction += '_closer' if delta_area > 0 else '_away'
    
    return direction


class YOLOTracker:
    """YOLO object tracker for USB camera using MNN inference"""
    
    def __init__(self, model_path="best_sim.mnn", conf_thresh=0.3, iou_thresh=0.45):
        self.model_path = model_path
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.interpreter = None
        self.session = None
        self.input_tensor = None
        self.output_tensor = None
        
        # Tracking variables
        self.prev_detections = {}
        self.track_id = 0
        self.detection_lock = Lock()
        
        if MNN_AVAILABLE:
            self.load_model()
    
    def load_model(self):
        """Load MNN model for inference"""
        try:
            if not os.path.exists(self.model_path):
                logging.warning(f"Model file {self.model_path} not found")
                return False
                
            self.interpreter = MNN.Interpreter(self.model_path)
            self.session = self.interpreter.createSession()
            self.input_tensor = self.interpreter.getSessionInput(self.session)
            self.output_tensor = self.interpreter.getSessionOutput(self.session)
            logging.info(f"MNN model loaded: {self.model_path}")
            return True
        except Exception as e:
            logging.error(f"Failed to load MNN model: {e}")
            return False
    
    def detect(self, frame):
        """Run YOLO detection on frame"""
        if not MNN_AVAILABLE or self.session is None:
            return []
            
        try:
            # Preprocess frame
            img, ratio, pad = letterbox(frame, new_shape=(320, 320))
            img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, HWC to CHW
            img = np.ascontiguousarray(img).astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=0)  # Add batch dimension
            
            # Run inference
            input_data = MNN.Tensor((1, 3, 320, 320), MNN.Halide_Type_Float, img, MNN.Tensor_DimensionType_Caffe)
            self.input_tensor.copyFrom(input_data)
            self.interpreter.runSession(self.session)
            
            # Get output
            output_data = MNN.Tensor((1, 6300, 7), MNN.Halide_Type_Float, np.zeros((1, 6300, 7), dtype=np.float32), MNN.Tensor_DimensionType_Caffe)
            self.output_tensor.copyTo(output_data)
            prediction = torch.tensor(output_data.getNumpyData())
            
            # Post-process
            detections = non_max_suppression_mnnd(prediction, self.conf_thresh, self.iou_thresh)
            
            # Scale detections back to original image
            if len(detections[0]) > 0:
                detections[0][:, :4] = self.scale_coords((320, 320), detections[0][:, :4], frame.shape[:2], ratio, pad)
            
            return detections[0].cpu().numpy() if len(detections[0]) > 0 else []
            
        except Exception as e:
            logging.error(f"Detection error: {e}")
            return []
    
    def scale_coords(self, img1_shape, coords, img0_shape, ratio, pad):
        """Scale coordinates from letterboxed image to original image"""
        coords[:, [0, 2]] -= pad[0]  # x padding
        coords[:, [1, 3]] -= pad[1]  # y padding
        coords[:, :4] /= ratio[0]
        
        # Clip coordinates
        coords[:, [0, 2]] = coords[:, [0, 2]].clamp(0, img0_shape[1])  # width
        coords[:, [1, 3]] = coords[:, [1, 3]].clamp(0, img0_shape[0])  # height
        return coords
    
    def detect_and_draw(self, frame):
        """Detect objects and draw bounding boxes on frame using mnn_detect.py logic"""
        if not self.session or not MNN_AVAILABLE:
            return frame
            
        try:
            # Skip detection if frame is None or empty
            if frame is None or frame.size == 0:
                return frame
                
            # Preprocess frame using mnn_detect.py logic
            img, ratio, dwdh = letterbox(frame, 320, stride=32)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
            img = transforms.ToTensor()(img)
            img = img.unsqueeze(0)  
            img = img.numpy().astype(np.float32)
            
            # Run inference
            input_tensor = MNN.Tensor((1, 3, 320, 320), MNN.Halide_Type_Float, img, MNN.Tensor_DimensionType_Caffe)
            self.input_tensor.copyFrom(input_tensor)
            self.interpreter.runSession(self.session)
            
            # Get output
            output_tensor = self.interpreter.getSessionOutput(self.session)
            output_data = output_tensor.getData()
            out_shape = output_tensor.getShape()  
            output = np.array(output_data).reshape(out_shape)
            output = torch.from_numpy(output)
            
            # Post-process using mnn_detect.py logic
            output = non_max_suppression_mnnd(output, self.conf_thresh, self.iou_thresh, nc=80)[0]
            
            # Draw detections on frame
            if output.shape[0] > 0:
                # Scale coordinates back to original frame
                output[:, [0, 2]] -= dwdh[0]
                output[:, [1, 3]] -= dwdh[1]
                output[:, :4] /= ratio[0]
                output[:, 0::2].clamp_(0, frame.shape[1])  # width
                output[:, 1::2].clamp_(0, frame.shape[0])  # height
                
                # Draw bounding boxes
                for det in output:
                    self.plot_one_box(det, frame)
            
            return frame
            
        except Exception as e:
            logging.error(f"Detection and drawing error: {e}")
            return frame
            
            # Draw detections on frame
            if output.shape[0] > 0:
                # Scale coordinates back to original frame
                output[:, [0, 2]] -= dwdh[0]
                output[:, [1, 3]] -= dwdh[1]
                output[:, :4] /= ratio[0]
                output[:, 0::2].clamp_(0, frame.shape[1])  # width
                output[:, 1::2].clamp_(0, frame.shape[0])  # height
                
                # Draw bounding boxes
                for det in output:
                    self.plot_one_box(det, frame)
            
            return frame
            
        except Exception as e:
            logging.error(f"Detection and drawing error: {e}")
            return frame
    
    def plot_one_box(self, x, im, color=None, label=None, line_thickness=None):
        """Plot one bounding box on image using mnn_detect.py logic"""
        tl = line_thickness or round(0.002 * (im.shape[0] + im.shape[1]) / 2) + 1
        color = color or [random.randint(0, 255) for _ in range(3)]
        c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
        cv2.rectangle(im, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
        tf = max(tl - 1, 1)

        cls_id = int(x[5])
        cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
        label = f'{cls_name} {x[4]:.2f}'
        t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
        c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3
        cv2.rectangle(im, c1, c2, color, -1, cv2.LINE_AA)
        cv2.putText(im, label, (c1[0], c1[1] - 2), 0, tl / 3, [255, 255, 255], thickness=tf, lineType=cv2.LINE_AA)


class USBCameraStreamingOutput:
    """Streaming output for USB camera using OpenCV"""
    
    def __init__(self):
        self.frame = None
        self.buffer = io.BytesIO()
        self.condition = Condition()
        self.detection_enabled = False
        self.tracker = None
        
    def enable_detection(self, enable=True):
        """Enable/disable object detection"""
        self.detection_enabled = enable
        
    def set_tracker(self, tracker):
        """Set YOLO tracker"""
        self.tracker = tracker
        
    def write_frame(self, frame):
        """Write frame to buffer"""
        try:
            # Apply detection if enabled
            if self.detection_enabled and self.tracker is not None:
                detections = self.tracker.detect(frame)
                for det in detections:
                    plot_one_box(det, frame)
            
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret:
                with self.condition:
                    self.buffer.seek(0)
                    self.buffer.write(buffer.tobytes())
                    self.buffer.truncate()
                    self.condition.notify_all()
        except Exception as e:
            logging.error(f"Frame write error: {e}")
    
    def read(self, size=-1):
        """Read frame data"""
        with self.condition:
            self.condition.wait()
            self.buffer.seek(0)
            return self.buffer.read()


class USBCameraStreamingHandler(server.BaseHTTPRequestHandler):
    """HTTP handler for USB camera stream"""
    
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
                    with self.server.output.condition:
                        self.server.output.condition.wait()
                        self.server.output.buffer.seek(0)
                        frame_data = self.server.output.buffer.read()
                    
                    if len(frame_data) > 0:
                        self.wfile.write(b'--FRAME\r\n')
                        self.wfile.write(b'Content-Type: image/jpeg\r\n')
                        self.wfile.write(f'Content-Length: {len(frame_data)}\r\n'.encode())
                        self.wfile.write(b'\r\n')
                        self.wfile.write(frame_data)
                        self.wfile.write(b'\r\n')
                        self.wfile.flush()  # Ensure data is sent immediately
            except Exception as e:
                logging.warning(f'Removed streaming client {self.client_address}: {e}')
        else:
            self.send_error(404)
            self.end_headers()


class USBCameraStreamingServer(socketserver.ThreadingMixIn, server.HTTPServer):
    """Threaded HTTP server for USB camera stream"""
    allow_reuse_address = True
    daemon_threads = True
    
    def __init__(self, server_address, RequestHandlerClass, output):
        super().__init__(server_address, RequestHandlerClass)
        self.output = output


class USBCameraStreamer:
    """Class to manage USB camera streaming with YOLO detection"""
    
    def __init__(self, camera_index=0, model_path="best_sim.mnn", conf_thresh=0.3, iou_thresh=0.45):
        """
        Constructor
        :param camera_index: USB camera index (usually 0 for first camera)
        :param model_path: Path to MNN model file
        :param conf_thresh: Confidence threshold for detections
        :param iou_thresh: IoU threshold for NMS
        """
        self.camera_index = camera_index
        self.cap = None
        self.stream_active = False
        self.detection_active = False
        self.stream_thread = None
        self.capture_thread = None
        self.server = None
        self.output = None
        
        # Initialize YOLO tracker
        if MNN_AVAILABLE:
            self.tracker = YOLOTracker(model_path, conf_thresh, iou_thresh)
            logging.info("YOLO tracker initialized")
        else:
            self.tracker = None
            logging.warning("MNN not available, detection features disabled")
    
    def list_cameras(self):
        """List available USB cameras"""
        cameras = []
        for i in range(10):  # Check first 10 camera indices
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                cameras.append(i)
                cap.release()
        return cameras
    
    def is_stream_active(self):
        """Check if stream is active"""
        return (self.stream_active and self.cap is not None and 
                self.server is not None and self.output is not None)
    
    def is_detection_active(self):
        """Check if detection is active"""
        return self.detection_active and MNN_AVAILABLE and self.tracker is not None
    
    def toggle_detection(self, enable=None):
        """
        Toggle detection on/off
        :param enable: If provided, set detection to this state. If None, toggle current state
        :return: New detection state
        """
        if not self.is_stream_active():
            logging.warning("Cannot toggle detection: stream is not active")
            return False
            
        if not MNN_AVAILABLE or self.tracker is None:
            logging.warning("Cannot toggle detection: MNN model not available")
            return False
        
        if enable is None:
            # Toggle current state
            self.detection_active = not self.detection_active
        else:
            # Set to specific state
            self.detection_active = enable
        
        logging.info(f"Detection {'enabled' if self.detection_active else 'disabled'}")
        return self.detection_active
    
    def get_detection_status(self):
        """Get the current detection status"""
        return {
            'active': self.detection_active,
            'model_loaded': MNN_AVAILABLE and self.tracker is not None
        }
    
    def start_stream(self, enable_detection=False):
        """
        Start USB camera stream
        :param enable_detection: Enable object detection
        :return: Tuple of (success, error_message)
        """
        try:
            # Stop any existing stream
            self.stop_stream()
            
            # Initialize camera
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                return False, f"Failed to open camera {self.camera_index}"
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Initialize streaming output
            self.output = StreamingOutput()
            
            # Enable detection if requested
            if enable_detection and self.tracker:
                self.detection_active = True
                logging.info("USB camera detection enabled")
            else:
                self.detection_active = False
            
            # Set stream active before starting threads
            self.stream_active = True
            
            # Start capture thread
            self.capture_thread = Thread(target=self._capture_frames)
            self.capture_thread.daemon = True
            self.capture_thread.start()
            
            # Start HTTP server
            address = ('', 8080)
            self.server = USBCameraStreamingServer(address, USBCameraStreamingHandler, self.output)
            self.stream_thread = Thread(target=self.server.serve_forever)
            self.stream_thread.daemon = True
            self.stream_thread.start()
            
            logging.info(f"USB camera stream started on port 8080")
            return True, ""
            
        except Exception as e:
            error = str(e)
            logging.error(f"Failed to start USB camera stream: {error}")
            self.stop_stream()
            return False, error
    
    def _capture_frames(self):
        """Capture frames from USB camera"""
        logging.info("Starting frame capture thread")
        frame_count = 0
        while self.stream_active and self.cap is not None:
            try:
                ret, frame = self.cap.read()
                if ret and self.output:
                    frame_count += 1
                    if frame_count % 30 == 0:  # Log every 30 frames
                        logging.info(f"Captured {frame_count} frames, frame shape: {frame.shape}")
                    
                    # Apply detection if enabled (simplified for debugging)
                    if self.detection_active and self.tracker:
                        try:
                            frame = self.tracker.detect_and_draw(frame)
                        except Exception as e:
                            logging.error(f"Detection error: {e}")
                            # Continue with original frame if detection fails
                    
                    # Encode frame as JPEG
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
                    result, encimg = cv2.imencode('.jpg', frame, encode_param)
                    
                    if result:
                        # Write JPEG data to output stream
                        jpeg_data = encimg.tobytes()
                        if frame_count == 1:  # Log first frame
                            logging.info(f"First JPEG frame encoded: {len(jpeg_data)} bytes")
                        self.output.write(jpeg_data)
                    else:
                        logging.error("Failed to encode frame as JPEG")
                else:
                    if not ret:
                        logging.warning("Failed to read frame from camera")
                    time.sleep(0.01)  # Small delay if no frame
            except Exception as e:
                logging.error(f"Frame capture error: {e}")
                time.sleep(0.1)  # Longer delay on error to prevent spam
        
        logging.info("Frame capture thread stopped")
    
    def stop_stream(self):
        """Stop USB camera stream"""
        try:
            self.stream_active = False
            self.detection_active = False
            
            # Stop HTTP server properly
            if self.server:
                try:
                    # Force close the server socket
                    self.server.server_close()
                    self.server.shutdown()
                    self.server = None
                    # Give time for socket to be released
                    time.sleep(0.5)
                except Exception as e:
                    logging.warning(f"Error stopping server: {e}")
                    self.server = None
            
            # Stop threads
            if self.capture_thread and self.capture_thread.is_alive():
                self.capture_thread.join(timeout=2)
                self.capture_thread = None
            
            if self.stream_thread and self.stream_thread.is_alive():
                self.stream_thread.join(timeout=2)
                self.stream_thread = None
            
            # Release camera
            if self.cap:
                self.cap.release()
                self.cap = None
            
            self.output = None
            logging.info("USB camera stream stopped")
            return True
            
        except Exception as e:
            logging.error(f"Error stopping USB camera stream: {e}")
            return False
    
    def get_camera_info(self):
        """Get camera information"""
        if not self.cap:
            return None
        
        return {
            'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': int(self.cap.get(cv2.CAP_PROP_FPS)),
            'backend': self.cap.getBackendName()
        }


def main():
    """Main function for testing USB camera stream"""
    logging.basicConfig(level=logging.INFO)
    
    streamer = USBCameraStreamer(camera_index=0)
    
    # List available cameras
    cameras = streamer.list_cameras()
    print(f"Available cameras: {cameras}")
    
    if not cameras:
        print("No USB cameras found!")
        return
    
    # Start stream
    success, error = streamer.start_stream(enable_detection=True)
    if success:
        print("USB camera stream started successfully!")
        print("Open http://localhost:8080 in your browser")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping stream...")
    else:
        print(f"Failed to start stream: {error}")
    
    streamer.stop_stream()


if __name__ == '__main__':
    main()
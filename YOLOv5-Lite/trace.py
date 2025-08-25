import MNN
import cv2
import torch
import random
import numpy as np
from torchvision import transforms
import torchvision
import time
import os

CLASS_NAMES = ['cat', 'dog']

def xywh2xyxy(x):
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y

def letterbox(img, new_shape=(320, 320), color=(114, 114, 114), stride=32):
    shape = img.shape[:2]
    if isinstance(new_shape, int):  
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, ratio, (dw, dh)

def non_max_suppression_mnnd(prediction, conf_thres=0.25, iou_thres=0.45, nc=None):
    output = [torch.zeros((0, 6), device=prediction.device)] * prediction.shape[0]
    max_wh = 4096
    xc = prediction[..., 4] > conf_thres
    for xi, x in enumerate(prediction):
        x = x[xc[xi]]
        if not x.shape[0]:
            continue
        obj_conf = x[:, 4:5]
        cls_conf = obj_conf * x[:, 5:]
        box = xywh2xyxy(x[:, :4])
        conf, j = cls_conf.max(1, keepdim=True)
        x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]
        if x.shape[0] == 0:
            continue
        c = x[:, 5:6] * max_wh
        boxes, scores = x[:, :4] + c, x[:, 4]
        i = torchvision.ops.nms(boxes, scores, iou_thres)
        output[xi] = x[i].view(-1, 6)
    return output

def plot_one_box(x, im, color=None, line_thickness=3):
    tl = line_thickness or round(0.002 * (im.shape[0] + im.shape[1]) / 2) + 1
    color = color or [random.randint(0, 255) for _ in range(3)]
    c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
    cv2.rectangle(im, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
    cls_id = int(x[5])
    cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
    label = f'{cls_name} {x[4]:.2f}'
    t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tl - 1)[0]
    c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3
    cv2.rectangle(im, c1, c2, color, -1, cv2.LINE_AA)
    cv2.putText(im, label, (c1[0], c1[1] - 2), 0, tl / 3, [255, 255, 255], thickness=tl - 1, lineType=cv2.LINE_AA)

def compute_motion(prev, curr, prev_area, curr_area, xy_thresh=15, area_thresh=0.15):
    if curr is None:
        return 'backward'
    if prev is None:
        return 'stay'
    dx, dy = curr[0] - prev[0], curr[1] - prev[1]
    delta_area = (curr_area - prev_area) / (prev_area + 1e-5)
    direction = 'stay'
    if abs(dx) > xy_thresh and abs(dx) > abs(dy):
        direction = 'right' if dx > 0 else 'left'
    elif abs(dy) > xy_thresh:
        direction = 'down' if dy > 0 else 'up'
    if delta_area > area_thresh:
        return 'backward'
    elif delta_area < -area_thresh:
        return 'forward'
    return direction

def process_video(weight_path, video_path, save_path='output.mp4'):
    interpreter = MNN.Interpreter(weight_path)
    session = interpreter.createSession()
    input_tensor = interpreter.getSessionInput(session)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[Error] Failed to open video.")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out_video = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    last_positions = {}
    last_areas = {}
    last_cmd_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img, ratio, dwdh = letterbox(frame, 320)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        img = transforms.ToTensor()(img).unsqueeze(0).numpy().astype(np.float32)
        input_tensor.copyFrom(MNN.Tensor((1, 3, 320, 320), MNN.Halide_Type_Float, img, MNN.Tensor_DimensionType_Caffe))
        interpreter.runSession(session)

        output_tensor = interpreter.getSessionOutput(session)
        output = np.array(output_tensor.getData()).reshape(output_tensor.getShape())
        output = torch.from_numpy(output)
        detections = non_max_suppression_mnnd(output, 0.3, 0.45, nc=80)[0]

        im = frame.copy()
        curr_time = time.time()
        tracked = {}

        if detections.shape[0] > 0:
            detections[:, [0, 2]] -= dwdh[0]
            detections[:, [1, 3]] -= dwdh[1]
            detections[:, :4] /= ratio[0]
            detections[:, 0::2].clamp_(0, w)
            detections[:, 1::2].clamp_(0, h)

            for det in detections:
                cls_id = int(det[5])
                if cls_id >= len(CLASS_NAMES):
                    continue
                cx = float((det[0] + det[2]) / 2)
                cy = float((det[1] + det[3]) / 2)
                area = float((det[2] - det[0]) * (det[3] - det[1]))
                tracked[cls_id] = ((cx, cy), area)
                plot_one_box(det, im)

        if curr_time - last_cmd_time >= 1.0:
            for cls_id in range(len(CLASS_NAMES)):
                prev_pos = last_positions.get(cls_id)
                prev_area = last_areas.get(cls_id, 0)
                curr_info = tracked.get(cls_id, (None, None))
                direction = compute_motion(prev_pos, curr_info[0], prev_area, curr_info[1])
                print(f"[Command] {CLASS_NAMES[cls_id]}: {direction}")
                if curr_info[0] is not None:
                    last_positions[cls_id] = curr_info[0]
                    last_areas[cls_id] = curr_info[1]
            last_cmd_time = curr_time

        out_video.write(im)
        cv2.imshow("YOLO Tracking", im)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out_video.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    weight_path = "best_sim.mnn"
    video_path = "cat_video.mp4"
    # video_path = 0  # use camera
    process_video(weight_path, video_path)

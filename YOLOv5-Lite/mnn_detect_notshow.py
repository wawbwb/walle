import MNN
import cv2
import torch
import random
import numpy as np
from torchvision import transforms
import torchvision
import os
import time

CLASS_NAMES = ['cat', 'dog']

def xywh2xyxy(x):
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y

def letterbox(img, new_shape=(320, 320), color=(114, 114, 114), auto=False, scaleFill=False, scaleup=True, stride=32):
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)

    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, ratio, (dw, dh)

def non_max_suppression_mnnd(prediction, conf_thres=0.25, iou_thres=0.45, classes=None, agnostic=False, nc=None):
    output = []
    min_wh, max_wh = 2, 4096
    xc = prediction[..., 4] > conf_thres
    output = [torch.zeros((0, 6), device=prediction.device)] * prediction.shape[0]
    for xi, x in enumerate(prediction):
        x = x[xc[xi]]
        if not x.shape[0]:
            continue
        cx, cy, w, h = x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:4]
        obj_conf = x[:, 4:5]
        cls_conf = x[:, 5:]
        cls_conf = obj_conf * cls_conf
        box = xywh2xyxy(x[:, :4])
        conf, j = cls_conf.max(1, keepdim=True)
        x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]
        if x.shape[0] == 0:
            continue
        c = x[:, 5:6] * (0 if agnostic else max_wh)
        boxes, scores = x[:, :4] + c, x[:, 4]
        i = torchvision.ops.nms(boxes, scores, iou_thres)
        output[xi] = x[i].view(-1, 6)
    return output

def plot_one_box(x, im, color=None, line_thickness=3):
    assert im.data.contiguous, 'Image not contiguous.'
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

def process_video(weight_path, video_path, save_path='output.mp4'):
    print("[Info] Loading the MNN model...")
    interpreter = MNN.Interpreter(weight_path)
    session = interpreter.createSession()
    input_tensor = interpreter.getSessionInput(session)
    print("[Info] MNN model loaded successfully.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[Error] The video stream cannot be opened")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_video = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))


    is_camera = False
    if isinstance(video_path, int):
        is_camera = True
    else:
        try:
            int(video_path)
            is_camera = True
        except:
            is_camera = False

    video_name = video_path if not is_camera else "camera"

    frame_idx = 0
    total_start_time = time.time()  

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        start_time = time.time()

        img, ratio, dwdh = letterbox(frame, 320, stride=32)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        img = transforms.ToTensor()(img)
        img = img.unsqueeze(0)  
        img = img.numpy().astype(np.float32)

        input_tensor.copyFrom(MNN.Tensor((1, 3, 320, 320), MNN.Halide_Type_Float, img, MNN.Tensor_DimensionType_Caffe))

        interpreter.runSession(session)

        output_tensor = interpreter.getSessionOutput(session)
        output_data = output_tensor.getData()
       
        out_shape = output_tensor.getShape()  
        output = np.array(output_data).reshape(out_shape)
        output = torch.from_numpy(output)

        output = non_max_suppression_mnnd(output, 0.3, 0.45, nc=80)[0]

        if output.shape[0] > 0:
            output[:, [0, 2]] -= dwdh[0]
            output[:, [1, 3]] -= dwdh[1]
            output[:, :4] /= ratio[0]
            output[:, 0::2].clamp_(0, w)
            output[:, 1::2].clamp_(0, h)

        im = frame.copy()
        for det in output:
            plot_one_box(det, im)

        out_video.write(im)

        end_time = time.time()
        elapsed = end_time - start_time

        
        cls_names_in_frame = []
        for det in output:
            cls_id = int(det[5])
            if cls_id < len(CLASS_NAMES):
                cls_names_in_frame.append(CLASS_NAMES[cls_id])
            else:
                cls_names_in_frame.append(str(cls_id))
        cls_count = len(cls_names_in_frame)

       
        if not is_camera:
            print(f"video 1/1 ({frame_idx}/{total_frames}) {os.path.abspath(video_name)}: {w}x{h} {cls_count} {', '.join(cls_names_in_frame)}, Done. ({elapsed:.3f}s)")
        else:
            print(f"camera ({frame_idx}) Done. ({elapsed:.3f}s)")

    cap.release()
    out_video.release()
    cv2.destroyAllWindows()

    total_end_time = time.time()  
    total_elapsed = total_end_time - total_start_time
    print(f"[Info] The reasoning is completed. The video is saved as {save_path}")
    print(f"[Info] Total processing time: {total_elapsed:.3f} seconds.")

if __name__ == '__main__':
    weight_path = "best_sim.mnn"  
    video_path = "cat_video.mp4"
    process_video(weight_path, video_path)

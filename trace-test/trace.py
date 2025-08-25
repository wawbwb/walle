from flask import Flask, request, jsonify, render_template_string
import json
import time
import threading
from queue import Queue
# import serial  # 暂时屏蔽
import sys
import os

app = Flask(__name__)

class ServoController:
    def __init__(self, port='/dev/ttyUSB0', baudrate=9600):
        self.serial_connection = None
        self.port = port
        self.baudrate = baudrate
        self.is_executing = False
        self.execution_thread = None
        self.command_queue = Queue()
        
        # 连接Arduino (屏蔽)
        # self.connect_arduino()
        print("Arduino连接已屏蔽，仅验证控制逻辑")
    
    def connect_arduino(self):
        """连接Arduino串口 (屏蔽)"""
        # try:
        #     self.serial_connection = serial.Serial(self.port, self.baudrate, timeout=1)
        #     time.sleep(2)  # 等待Arduino初始化
        #     print(f"已连接Arduino: {self.port}")
        #     return True
        # except Exception as e:
        #     print(f"Arduino连接失败: {e}")
        #     return False
        print("Arduino连接功能已屏蔽")
        return True
    
    def send_command(self, pan_angle, tilt_angle):
        """发送舵机控制命令 (仅打印，不发送)"""
        try:
            # 限制角度范围
            pan_angle = max(0, min(180, int(pan_angle)))
            tilt_angle = max(0, min(180, int(tilt_angle)))
            
            # 发送命令格式: "P90T45\n" (Pan90度, Tilt45度)
            command = f"P{pan_angle}T{tilt_angle}\n"
            # self.serial_connection.write(command.encode())  # 屏蔽实际发送
            
            print(f"[模拟发送] 命令: {command.strip()} -> Pan={pan_angle}°, Tilt={tilt_angle}°")
            return True
        except Exception as e:
            print(f"命令处理失败: {e}")
            return False
    
    def execute_trajectory(self, trajectory_points, delay=0.1):
        """执行轨迹 (仅模拟)"""
        self.is_executing = True
        print(f"\n=== 开始执行轨迹，共 {len(trajectory_points)} 个控制点 ===")
        
        for i, point in enumerate(trajectory_points):
            if not self.is_executing:
                print("轨迹执行被中断")
                break
            
            pan = point['pan']
            tilt = point['tilt']
            
            if self.send_command(pan, tilt):
                print(f"[{i+1:3d}/{len(trajectory_points)}] 执行点: Pan={pan:3d}°, Tilt={tilt:3d}°")
            else:
                print(f"执行点 {i+1} 失败")
                break
            
            time.sleep(delay)
        
        self.is_executing = False
        print("=== 轨迹执行完成 ===\n")
    
    def start_trajectory_execution(self, trajectory_points, delay=0.05):
        """在新线程中执行轨迹"""
        if self.is_executing:
            return False
        
        print(f"准备执行轨迹: 延时={delay}s/点")
        self.execution_thread = threading.Thread(
            target=self.execute_trajectory, 
            args=(trajectory_points, delay)
        )
        self.execution_thread.daemon = True
        self.execution_thread.start()
        return True
    
    def stop_execution(self):
        """停止轨迹执行"""
        self.is_executing = False
        if self.execution_thread and self.execution_thread.is_alive():
            self.execution_thread.join(timeout=1)
        print("轨迹执行已停止")

# 初始化舵机控制器
servo_controller = ServoController()

@app.route('/')
def index():
    """主页面"""
    try:
        with open('trajectory_web.html', 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return """
        <h1>错误</h1>
        <p>找不到 trajectory_web.html 文件</p>
        <p>请确保该文件位于同一目录下</p>
        """

@app.route('/execute_trajectory', methods=['POST'])
def execute_trajectory():
    """执行轨迹API"""
    try:
        data = request.get_json()
        trajectory = data.get('trajectory', [])
        
        if not trajectory:
            return jsonify({
                'status': 'error',
                'message': '轨迹数据为空'
            })
        
        # 打印接收到的轨迹数据进行调试
        print(f"\n收到轨迹数据:")
        print(f"  - 总点数: {len(trajectory)}")
        print(f"  - 前5个点: {trajectory[:5]}")
        print(f"  - 角度范围: Pan({min(p['pan'] for p in trajectory)}-{max(p['pan'] for p in trajectory)}°), Tilt({min(p['tilt'] for p in trajectory)}-{max(p['tilt'] for p in trajectory)}°)")
        
        # 开始执行轨迹
        success = servo_controller.start_trajectory_execution(trajectory, delay=0.05)
        
        if success:
            return jsonify({
                'status': 'success',
                'message': f'开始执行轨迹，共{len(trajectory)}个控制点'
            })
        else:
            return jsonify({
                'status': 'error',
                'message': '轨迹正在执行中，请稍后再试'
            })
            
    except Exception as e:
        print(f"执行轨迹时出错: {e}")
        return jsonify({
            'status': 'error',
            'message': f'执行失败: {str(e)}'
        })

@app.route('/stop_trajectory', methods=['POST'])
def stop_trajectory():
    """停止轨迹执行API"""
    try:
        servo_controller.stop_execution()
        return jsonify({
            'status': 'success',
            'message': '轨迹执行已停止'
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'停止失败: {str(e)}'
        })

@app.route('/servo_status')
def servo_status():
    """获取舵机状态"""
    return jsonify({
        'is_executing': servo_controller.is_executing,
        'connected': True  # 模拟连接状态
    })

# 测试路由：手动发送控制命令
@app.route('/test_command/<int:pan>/<int:tilt>')
def test_command(pan, tilt):
    """测试单个命令"""
    success = servo_controller.send_command(pan, tilt)
    return jsonify({
        'status': 'success' if success else 'error',
        'message': f'测试命令: Pan={pan}°, Tilt={tilt}°',
        'command': f'P{pan}T{tilt}'
    })

if __name__ == '__main__':
    print("=== 双自由度云台轨迹控制系统启动 (仅验证模式) ===")
    print("Arduino通信已屏蔽，仅验证轨迹解析逻辑")
    print("请在浏览器中访问: http://localhost:5000")
    print("测试命令: http://localhost:5000/test_command/90/45")
    
    # 模拟测试Arduino连接
    print("模拟Arduino连接正常")
    # 发送测试命令
    servo_controller.send_command(90, 90)  # 舵机回中
    
    app.run(debug=True, host='0.0.0.0', port=5001)
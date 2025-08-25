"""
轨迹控制模块
负责处理轨迹绘制、解析和执行功能
"""

import threading
import time
import logging
from queue import Queue

logger = logging.getLogger(__name__)

class TrajectoryController:
    """轨迹控制器类"""
    
    def __init__(self, arduino_device):
        """
        初始化轨迹控制器
        :param arduino_device: Arduino设备实例
        """
        self.arduino_device = arduino_device
        self.is_executing = False
        self.execution_thread = None
        self.current_trajectory = []
        self.command_queue = Queue()
    
    def send_servo_command(self, pan_angle, tilt_angle):
        """
        发送舵机控制命令
        :param pan_angle: 横向舵机角度 (0-180)
        :param tilt_angle: 纵向舵机角度 (0-180)
        :return: 发送是否成功
        """
        try:
            # 限制角度范围
            pan_angle = max(0, min(180, int(pan_angle)))
            tilt_angle = max(0, min(180, int(tilt_angle)))
            
            # 检查Arduino连接状态
            if not self.arduino_device.is_connected():
                logger.error("Arduino未连接，无法发送舵机命令")
                return False
            
            # 构建舵机命令格式 - 发送组合命令更高效
            combined_command = f"P{pan_angle}T{tilt_angle}"
            
            # 发送命令到Arduino
            success = self.arduino_device.send_command(combined_command)
            
            if success:
                logger.info(f"舵机命令发送成功: Pan={pan_angle}°, Tilt={tilt_angle}°")
            else:
                logger.error(f"舵机命令发送失败: Pan={pan_angle}°, Tilt={tilt_angle}°")
            
            return success
            
        except Exception as e:
            logger.error(f"舵机命令处理失败: {e}")
            return False
    
    def parse_trajectory_data(self, trajectory_data):
        """
        解析轨迹数据
        :param trajectory_data: 来自前端的轨迹数据
        :return: 解析后的舵机命令列表
        """
        servo_commands = []
        
        try:
            for point in trajectory_data:
                if 'pan' in point and 'tilt' in point:
                    pan = max(0, min(180, int(point['pan'])))
                    tilt = max(0, min(180, int(point['tilt'])))
                    servo_commands.append({'pan': pan, 'tilt': tilt})
            
            logger.info(f"轨迹解析完成: {len(servo_commands)}个控制点")
            return servo_commands
            
        except Exception as e:
            logger.error(f"轨迹数据解析失败: {e}")
            return []
    
    def execute_trajectory(self, trajectory_points, delay=0.05):
        """
        执行轨迹
        :param trajectory_points: 轨迹控制点列表
        :param delay: 每个控制点之间的延时(秒)
        """
        self.is_executing = True
        logger.info(f"开始执行轨迹: {len(trajectory_points)}个控制点, 延时={delay}s")
        
        try:
            for i, point in enumerate(trajectory_points):
                if not self.is_executing:
                    logger.info("轨迹执行被中断")
                    break
                
                pan = point['pan']
                tilt = point['tilt']
                
                # 发送舵机命令
                if self.send_servo_command(pan, tilt):
                    logger.debug(f"执行点 [{i+1}/{len(trajectory_points)}]: Pan={pan}°, Tilt={tilt}°")
                else:
                    logger.error(f"执行点 {i+1} 失败，停止轨迹执行")
                    break
                
                # 延时
                time.sleep(delay)
            
        except Exception as e:
            logger.error(f"轨迹执行异常: {e}")
        finally:
            self.is_executing = False
            logger.info("轨迹执行完成")
    
    def start_trajectory_execution(self, trajectory_points, delay=0.05):
        """
        在新线程中执行轨迹
        :param trajectory_points: 轨迹控制点列表
        :param delay: 控制点间延时
        :return: 是否成功启动执行
        """
        if self.is_executing:
            logger.warning("轨迹正在执行中，无法启动新轨迹")
            return False
        
        try:
            self.current_trajectory = trajectory_points
            self.execution_thread = threading.Thread(
                target=self.execute_trajectory,
                args=(trajectory_points, delay),
                daemon=True
            )
            self.execution_thread.start()
            logger.info("轨迹执行线程已启动")
            return True
            
        except Exception as e:
            logger.error(f"启动轨迹执行失败: {e}")
            return False
    
    def stop_execution(self):
        """停止轨迹执行"""
        try:
            self.is_executing = False
            
            if self.execution_thread and self.execution_thread.is_alive():
                self.execution_thread.join(timeout=2.0)
                
            logger.info("轨迹执行已停止")
            return True
            
        except Exception as e:
            logger.error(f"停止轨迹执行失败: {e}")
            return False
    
    def get_status(self):
        """
        获取当前状态
        :return: 状态字典
        """
        return {
            'is_executing': self.is_executing,
            'current_trajectory_length': len(self.current_trajectory),
            'arduino_connected': self.arduino_device.is_connected()
        }
    
    def reset_servos(self, pan_center=90, tilt_center=90):
        """
        舵机回中
        :param pan_center: 横向舵机中心角度
        :param tilt_center: 纵向舵机中心角度
        :return: 是否成功
        """
        logger.info(f"舵机回中: Pan={pan_center}°, Tilt={tilt_center}°")
        return self.send_servo_command(pan_center, tilt_center)

# 轨迹数据处理工具函数
def convert_canvas_to_servo_coords(canvas_points, canvas_width=600, canvas_height=400):
    """
    将画布坐标转换为舵机角度
    :param canvas_points: 画布坐标点列表
    :param canvas_width: 画布宽度
    :param canvas_height: 画布高度
    :return: 舵机角度列表
    """
    servo_commands = []
    
    try:
        for point in canvas_points:
            if 'x' in point and 'y' in point:
                # X轴映射到Pan (0-180度)
                pan = int((point['x'] / canvas_width) * 180)
                # Y轴映射到Tilt (0-180度，Y轴反向)
                tilt = int((1 - point['y'] / canvas_height) * 180)
                
                # 确保角度在有效范围内
                pan = max(0, min(180, pan))
                tilt = max(0, min(180, tilt))
                
                servo_commands.append({'pan': pan, 'tilt': tilt})
    
    except Exception as e:
        logger.error(f"坐标转换失败: {e}")
    
    return servo_commands
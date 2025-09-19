/**
 * 轨迹控制功能 - 与现有Wall-e界面集成
 */

class TrajectoryController {
    constructor(canvasId, statusId) {
        this.canvas = document.getElementById(canvasId);
        if (!this.canvas) {
            console.error(`Canvas element with id '${canvasId}' not found`);
            return;
        }
        
        this.ctx = this.canvas.getContext('2d');
        this.statusDiv = document.getElementById(statusId);
        
        if (!this.statusDiv) {
            console.error(`Status element with id '${statusId}' not found`);
            return;
        }
        
        this.isDrawingMode = false;
        this.isDrawing = false;
        this.trajectory = [];
        this.currentPath = [];
        
        // 设置Canvas的实际绘制尺寸
        this.setupCanvas();
        this.setupEventListeners();
        console.log('TrajectoryController initialized successfully');
    }
    
    setupCanvas() {
        // 设置Canvas绘制样式
        this.ctx.lineCap = 'round';
        this.ctx.lineJoin = 'round';
        this.ctx.lineWidth = 2;
        this.ctx.strokeStyle = '#007bff';
        
        console.log(`Canvas initialized with size: ${this.canvas.width}x${this.canvas.height}`);
    }
    
    setupEventListeners() {
        if (!this.canvas) return;
        
        this.canvas.addEventListener('mousedown', (e) => this.startPath(e));
        this.canvas.addEventListener('mousemove', (e) => this.drawPath(e));
        this.canvas.addEventListener('mouseup', () => this.endPath());
        this.canvas.addEventListener('mouseout', () => this.endPath());
    }
    
    enableDrawing() {
        this.isDrawingMode = true;
        this.showStatus('绘制模式已启用，在画布上拖动鼠标绘制轨迹', 'success');
    }
    
    startPath(e) {
        if (!this.isDrawingMode) return;
        
        this.isDrawing = true;
        this.currentPath = [];
        const rect = this.canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        
        this.currentPath.push({x, y});
        
        // 设置绘制样式
        this.ctx.strokeStyle = '#007bff';
        this.ctx.lineWidth = 2;
        this.ctx.lineCap = 'round';
        this.ctx.lineJoin = 'round';
        
        this.ctx.beginPath();
        this.ctx.moveTo(x, y);
    }
    
    drawPath(e) {
        if (!this.isDrawing) return;
        
        const rect = this.canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        
        this.currentPath.push({x, y});
        
        this.ctx.lineTo(x, y);
        this.ctx.stroke();
    }
    
    endPath() {
        if (!this.isDrawing || this.currentPath.length === 0) return;
        
        this.isDrawing = false;
        this.trajectory.push([...this.currentPath]);
        
        const totalPoints = this.trajectory.reduce((sum, path) => sum + path.length, 0);
        this.showStatus(`轨迹段已添加，当前共${this.trajectory.length}段，${totalPoints}个点`, 'success');
        
        // 更新命令预览
        this.updateCommandPreview();
    }
    
    clearCanvas() {
        if (!this.canvas) return;
        
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        this.trajectory = [];
        this.showStatus('轨迹已清除', 'info');
        
        // 清除命令预览
        this.updateCommandPreview();
        
        // 额外清除预览框中的内容
        const commandPreview = document.getElementById('trajectoryCommandPreview');
        if (commandPreview) {
            commandPreview.value = '尚未绘制轨迹，请在右侧画布上绘制轨迹路径...';
        }
    }
    
    // 新增：更新命令预览
    updateCommandPreview() {
        if (this.trajectory.length === 0) {
            // 如果全局函数存在，调用它
            if (typeof window.updateTrajectoryPreview === 'function') {
                window.updateTrajectoryPreview([]);
            }
            return;
        }
        
        // 转换轨迹为舵机命令
        const servoCommands = [];
        this.trajectory.forEach((path, pathIndex) => {
            path.forEach((point, pointIndex) => {
                const pan = Math.round((point.x / this.canvas.width) * 180);
                const tilt = Math.round((1 - point.y / this.canvas.height) * 180);
                
                // 限制角度范围
                const clampedPan = Math.max(0, Math.min(180, pan));
                const clampedTilt = Math.max(0, Math.min(180, tilt));
                
                servoCommands.push({
                    pan: clampedPan,
                    tilt: clampedTilt,
                    delay: 150 // 默认延时150ms
                });
            });
        });
        
        // 如果全局函数存在，调用它更新预览
        if (typeof window.updateTrajectoryPreview === 'function') {
            window.updateTrajectoryPreview(servoCommands);
        }
    }
    
    redrawTrajectory() {
        if (!this.canvas || this.trajectory.length === 0) return;
        
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        this.ctx.strokeStyle = '#007bff';
        this.ctx.lineWidth = 2;
        
        for (let pathIndex = 0; pathIndex < this.trajectory.length; pathIndex++) {
            const path = this.trajectory[pathIndex];
            if (path.length < 2) continue;
            
            this.ctx.beginPath();
            this.ctx.moveTo(path[0].x, path[0].y);
            
            for (let i = 1; i < path.length; i++) {
                this.ctx.lineTo(path[i].x, path[i].y);
            }
            
            this.ctx.stroke();
        }
    }
    
    executeTrajectory() {
        if (this.trajectory.length === 0) {
            this.showStatus('请先绘制轨迹', 'error');
            return;
        }
        
        // 转换坐标为舵机角度
        const servoCommands = [];
        this.trajectory.forEach(path => {
            path.forEach(point => {
                const pan = Math.round((point.x / this.canvas.width) * 180);
                const tilt = Math.round((1 - point.y / this.canvas.height) * 180);
                servoCommands.push({pan, tilt});
            });
        });
        
        // 添加调试信息
        console.log('发送轨迹数据:', {
            totalPaths: this.trajectory.length,
            totalPoints: servoCommands.length,
            firstFewPoints: servoCommands.slice(0, 5),
            angleRange: {
                pan: [Math.min(...servoCommands.map(p => p.pan)), Math.max(...servoCommands.map(p => p.pan))],
                tilt: [Math.min(...servoCommands.map(p => p.tilt)), Math.max(...servoCommands.map(p => p.tilt))]
            }
        });
        
        this.showStatus(`正在发送轨迹... (${servoCommands.length}个控制点)`, 'info');
        
        // 使用servoControl路由
        const formData = new FormData();
        formData.append('action', 'execute_trajectory');
        formData.append('trajectory', JSON.stringify(servoCommands));
        
        fetch('/servoControl', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}`);
            }
            return response.json();
        })
        .then(data => {
            if (data.status === 'OK') {
                this.showStatus(data.msg, 'success');
            } else {
                this.showStatus(`执行失败: ${data.msg || '未知错误'}`, 'error');
            }
        })
        .catch(error => {
            console.error('轨迹执行错误:', error);
            this.showStatus(`发送失败: ${error.message}`, 'error');
        });
    }
    
    stopExecution() {
        const formData = new FormData();
        formData.append('action', 'stop_trajectory');
        
        fetch('/servoControl', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            this.showStatus(data.msg, 'warning');
        })
        .catch(error => {
            this.showStatus(`停止失败: ${error.message}`, 'error');
        });
    }
    
    showStatus(message, type) {
        if (!this.statusDiv) return;
        
        this.statusDiv.textContent = message;
        const colors = {
            'success': {background: '#d4edda', color: '#155724'},
            'error': {background: '#f8d7da', color: '#721c24'},
            'warning': {background: '#fff3cd', color: '#856404'},
            'info': {background: '#d1ecf1', color: '#0c5460'}
        };
        
        if (colors[type]) {
            this.statusDiv.style.background = colors[type].background;
            this.statusDiv.style.color = colors[type].color;
        }
    }
}

// 舵机控制函数
function sendServoCommand() {
    const panSlider = document.getElementById('panSlider');
    const tiltSlider = document.getElementById('tiltSlider');
    
    if (!panSlider || !tiltSlider) {
        console.error('Servo sliders not found');
        if (window.showNotification) {
            showNotification('舵机控制滑块未找到', 'error');
        }
        return;
    }
    
    const pan = panSlider.value;
    const tilt = tiltSlider.value;
    
    const formData = new FormData();
    formData.append('action', 'single_servo');
    formData.append('pan', pan);
    formData.append('tilt', tilt);
    
    fetch('/servoControl', {
        method: 'POST',
        body: formData
    })
    .then(response => {
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }
        return response.json();
    })
    .then(data => {
        if (window.showNotification) {
            showNotification(data.msg || '舵机命令已发送', data.status === 'OK' ? 'success' : 'error');
        } else {
            console.log(data.msg || '舵机命令已发送');
        }
    })
    .catch(error => {
        if (window.showNotification) {
            showNotification(`发送失败: ${error.message}`, 'error');
        } else {
            console.error(`发送失败: ${error.message}`);
        }
    });
}

function resetServos() {
    const formData = new FormData();
    formData.append('action', 'reset_servos');
    
    fetch('/servoControl', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.status === 'OK') {
            document.getElementById('panSlider').value = 90;
            document.getElementById('tiltSlider').value = 90;
            document.getElementById('panValue').textContent = '90';
            document.getElementById('tiltValue').textContent = '90';
        }
        if (window.showNotification) {
            showNotification(data.msg, data.status === 'OK' ? 'success' : 'error');
        }
    });
}

// 全局轨迹控制器
let trajectoryController;

// 轨迹控制函数
function enableTrajectoryDrawing() {
    if (trajectoryController) trajectoryController.enableDrawing();
}

function clearTrajectory() {
    if (trajectoryController) {
        trajectoryController.clearCanvas();
        // 确保命令预览也被清除
        if (typeof window.updateTrajectoryPreview === 'function') {
            window.updateTrajectoryPreview([]);
        }
        // 直接清除预览框
        const commandPreview = document.getElementById('trajectoryCommandPreview');
        if (commandPreview) {
            commandPreview.value = '尚未绘制轨迹，请在右侧画布上绘制轨迹路径...';
        }
    }
}

function executeTrajectory() {
    if (trajectoryController) trajectoryController.executeTrajectory();
}

function stopTrajectoryExecution() {
    if (trajectoryController) trajectoryController.stopExecution();
}

// 初始化
document.addEventListener('DOMContentLoaded', function() {
    trajectoryController = new TrajectoryController('trajectoryCanvas', 'trajectoryStatus');
    
    // 滑块事件监听
    const panSlider = document.getElementById('panSlider');
    const tiltSlider = document.getElementById('tiltSlider');
    const panValue = document.getElementById('panValue');
    const tiltValue = document.getElementById('tiltValue');
    
    if (panSlider && panValue) {
        panSlider.addEventListener('input', function() {
            panValue.textContent = this.value;
        });
    }
    
    if (tiltSlider && tiltValue) {
        tiltSlider.addEventListener('input', function() {
            tiltValue.textContent = this.value;
        });
    }
});
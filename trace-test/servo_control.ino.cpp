/*
 * 双自由度云台舵机控制
 * 接收串口命令控制两个舵机
 * 命令格式: P90T45 (Pan舵机90度, Tilt舵机45度)
 */

#include <Servo.h>

// 舵机对象
Servo panServo;   // 横向(水平)舵机
Servo tiltServo;  // 纵向(垂直)舵机

// 舵机引脚定义
const int PAN_PIN = 9;   // 横向舵机连接到数字引脚9
const int TILT_PIN = 10; // 纵向舵机连接到数字引脚10

// 激光头控制引脚(可选)
const int LASER_PIN = 7;

// 当前舵机位置
int currentPan = 90;
int currentTilt = 90;

// 串口缓冲区
String inputString = "";
boolean stringComplete = false;

void setup() {
  // 初始化串口
  Serial.begin(9600);
  
  // 初始化舵机
  panServo.attach(PAN_PIN);
  tiltServo.attach(TILT_PIN);
  
  // 激光头控制引脚(可选)
  pinMode(LASER_PIN, OUTPUT);
  digitalWrite(LASER_PIN, HIGH);  // 启动激光头
  
  // 舵机回中
  panServo.write(90);
  tiltServo.write(90);
  
  Serial.println("双自由度云台初始化完成");
  Serial.println("命令格式: P<角度>T<角度> (如: P90T45)");
  
  delay(1000);
}

void loop() {
  // 处理串口数据
  serialEvent();
  
  // 如果收到完整命令，解析并执行
  if (stringComplete) {
    processCommand(inputString);
    inputString = "";
    stringComplete = false;
  }
  
  delay(10);
}

void serialEvent() {
  while (Serial.available()) {
    char inChar = (char)Serial.read();
    
    if (inChar == '\n') {
      stringComplete = true;
    } else {
      inputString += inChar;
    }
  }
}

void processCommand(String command) {
  command.trim();
  
  // 解析命令 P90T45
  int panIndex = command.indexOf('P');
  int tiltIndex = command.indexOf('T');
  
  if (panIndex == -1 || tiltIndex == -1) {
    Serial.println("错误: 命令格式不正确");
    return;
  }
  
  // 提取角度值
  String panStr = command.substring(panIndex + 1, tiltIndex);
  String tiltStr = command.substring(tiltIndex + 1);
  
  int panAngle = panStr.toInt();
  int tiltAngle = tiltStr.toInt();
  
  // 限制角度范围
  panAngle = constrain(panAngle, 0, 180);
  tiltAngle = constrain(tiltAngle, 0, 180);
  
  // 控制舵机
  moveServo(panAngle, tiltAngle);
  
  // 发送确认信息
  Serial.print("执行: Pan=");
  Serial.print(panAngle);
  Serial.print("° Tilt=");
  Serial.print(tiltAngle);
  Serial.println("°");
}

void moveServo(int panAngle, int tiltAngle) {
  // 平滑移动到目标位置
  int panSteps = abs(panAngle - currentPan);
  int tiltSteps = abs(tiltAngle - currentTilt);
  int maxSteps = max(panSteps, tiltSteps);
  
  if (maxSteps > 0) {
    for (int step = 0; step <= maxSteps; step++) {
      int newPan = map(step, 0, maxSteps, currentPan, panAngle);
      int newTilt = map(step, 0, maxSteps, currentTilt, tiltAngle);
      
      panServo.write(newPan);
      tiltServo.write(newTilt);
      
      delay(20); // 平滑移动延时
    }
  }
  
  // 更新当前位置
  currentPan = panAngle;
  currentTilt = tiltAngle;
}

// 激光头控制函数(可选)
void toggleLaser() {
  static boolean laserState = true;
  laserState = !laserState;
  digitalWrite(LASER_PIN, laserState);
  
  Serial.print("激光头: ");
  Serial.println(laserState ? "开" : "关");
}
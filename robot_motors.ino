#define TEST_MODE 0  // Naka-1 ito para umandar agad sa test. Ibalik sa 0 kapag ikakabit na sa Raspberry Pi/Laptop.


const int ENA = 11;  // PWM pin (speed ng left side)
const int IN1 = 13;
const int IN2 = 12;
const int IN3 = 9;
const int IN4 = 8;
const int ENB = 10;  // PWM pin (speed ng right side)

const int SPEED = 170;  // 0-255 bilis ng motor
const int TURN_SPEED = 170;
const unsigned long TIMEOUT_MS = 600;

unsigned long lastCmd = 0;

void setSide(int en, int inA, int inB, int speedVal, int dir) {
  if (dir == 0) {
    digitalWrite(inA, LOW);
    digitalWrite(inB, LOW);
    analogWrite(en, 0);
  } else if (dir > 0) {
    digitalWrite(inA, HIGH);
    digitalWrite(inB, LOW);
    analogWrite(en, speedVal);
  } else {
    digitalWrite(inA, LOW);
    digitalWrite(inB, HIGH);
    analogWrite(en, speedVal);
  }
}

void drive(int leftDir, int rightDir, int sp) {
  setSide(ENA, IN1, IN2, sp, leftDir);
  setSide(ENB, IN3, IN4, sp, rightDir);
}

void stopAll() {
  drive(0, 0, 0);
}
void forward() {
  drive(1, 1, SPEED);
}
void backward() {
  drive(-1, -1, SPEED);
}
void turnLeft() {
  drive(-1, 1, TURN_SPEED);
}
void turnRight() {
  drive(1, -1, TURN_SPEED);
}

void setup() {
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(ENB, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);
  stopAll();
  Serial.begin(9600);
  lastCmd = millis();
}

void loop() {
#if TEST_MODE
  forward();
  delay(1000);
  stopAll();
  delay(500);
  backward();
  delay(1000);
  stopAll();
  delay(500);
  turnLeft();
  delay(800);
  stopAll();
  delay(500);
  turnRight();
  delay(800);
  stopAll();
  delay(2000);
#else
  if (Serial.available() > 0) {
    char c = Serial.read();
    switch (c) {
      case 'F':
      case 'f':
        forward();
        lastCmd = millis();
        break;
      case 'B':
      case 'b':
        backward();
        lastCmd = millis();
        break;
      case 'L':
      case 'l':
        turnLeft();
        lastCmd = millis();
        break;
      case 'R':
      case 'r':
        turnRight();
        lastCmd = millis();
        break;
      case 'S':
      case 's':
        stopAll();
        lastCmd = millis();
        break;
      default: break;
    }
  }
  if (millis() - lastCmd > TIMEOUT_MS) {
    stopAll();
  }
#endif
}
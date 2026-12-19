void setup() {
  int pins[] = {10, 9, 8, 3, 4, 5};
  for (int i = 0; i < 6; i++) pinMode(pins[i], OUTPUT);
  digitalWrite(10, HIGH);  // ENA on
  digitalWrite(9, HIGH);   // IN1
  digitalWrite(8, LOW);    // IN2
  digitalWrite(3, HIGH);   // ENB on
  digitalWrite(4, HIGH);   // IN3
  digitalWrite(5, LOW);    // IN4
}
void loop() {}
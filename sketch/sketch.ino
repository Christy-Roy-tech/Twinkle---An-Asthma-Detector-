// Twinkle: chest accelerometer sampling for breathing rate.
//
// Reads the MPU-6050 at a fixed 50 samples per second and sends each sample
// to the Python program through the Bridge. Python does all the filtering.
//
// Wiring: MPU-6050 on the UNO header data pin D20 and clock pin D21
// (the default Wire bus), powered from 3.3 volts.
//
// NOT compiled or run on a real board by the author. Test it first.

#include <Arduino_RouterBridge.h>
#include <Wire.h>

constexpr uint8_t  MPU_ADDRESS      = 0x68;    // 0x69 if the AD0 pin is pulled high
constexpr uint32_t SAMPLE_PERIOD_US = 20000;   // 20 milliseconds = 50 samples per second

constexpr uint8_t REG_POWER      = 0x6B;
constexpr uint8_t REG_CONFIG     = 0x1A;
constexpr uint8_t REG_ACCEL_CFG  = 0x1C;
constexpr uint8_t REG_ACCEL_DATA = 0x3B;

uint32_t nextSampleUs = 0;
bool sensorReady = false;

bool writeRegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDRESS);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool readAcceleration(int16_t &ax, int16_t &ay, int16_t &az) {
  Wire.beginTransmission(MPU_ADDRESS);
  Wire.write(REG_ACCEL_DATA);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU_ADDRESS, 6) != 6) return false;

  // Read bytes into variables first: the order of two Wire.read() calls
  // inside one expression is not guaranteed in C++.
  uint8_t xh = Wire.read(), xl = Wire.read();
  uint8_t yh = Wire.read(), yl = Wire.read();
  uint8_t zh = Wire.read(), zl = Wire.read();
  ax = (int16_t)((xh << 8) | xl);
  ay = (int16_t)((yh << 8) | yl);
  az = (int16_t)((zh << 8) | zl);
  return true;
}

bool startSensor() {
  bool ok = writeRegister(REG_POWER, 0x01);      // wake up, use the gyroscope clock
  delay(100);                                    // let the sensor settle
  ok = ok && writeRegister(REG_ACCEL_CFG, 0x00); // range: plus or minus 2 g (16384 counts per g)
  ok = ok && writeRegister(REG_CONFIG, 0x04);    // built-in low-pass filter, about 21 hertz
  return ok;
}

void setup() {
  Bridge.begin();
  Monitor.begin();
  Wire.begin();
  Wire.setClock(400000);

  sensorReady = startSensor();
  Monitor.println(sensorReady ? "MPU-6050 ready"
                              : "MPU-6050 NOT responding: check wiring and address");
  nextSampleUs = micros() + SAMPLE_PERIOD_US;
}

void loop() {
  if (!sensorReady) {                            // retry once a second
    delay(1000);
    sensorReady = startSensor();
    return;
  }

  uint32_t now = micros();
  if ((int32_t)(now - nextSampleUs) < 0) return;         // not time yet

  // If we fell far behind (for example the Bridge stalled), restart the schedule
  // instead of sending a burst of back-to-back samples.
  if ((int32_t)(now - nextSampleUs) > 5 * (int32_t)SAMPLE_PERIOD_US) nextSampleUs = now;
  nextSampleUs += SAMPLE_PERIOD_US;

  int16_t ax, ay, az;
  if (readAcceleration(ax, ay, az)) {
    // Arguments: time in milliseconds, then raw counts for the three axes.
    Bridge.notify("imu_sample", (long)millis(), (int)ax, (int)ay, (int)az);
  }
}
